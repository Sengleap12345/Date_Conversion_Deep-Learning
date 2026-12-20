"""
Date normalization with a character-level Seq2Seq (Encoder-Decoder LSTM).

Input : human-written date, e.g.  "feb 17, 613"
Output: machine date YYYYMMDD,    "06130217"
"""
import random
import numpy as np

# ----------------------------------------------------------------------------
# 1. Load data
# ----------------------------------------------------------------------------
DATA_PATH = "date_data.txt"

pairs = []
with open(DATA_PATH, encoding="utf-8") as f:
    for line in f:
        if "#" not in line:
            continue
        tgt, src = line.split("#", 1)
        pairs.append((src.strip().lower(), tgt.strip()))   # lowercase the input

print("Number of examples:", len(pairs))
print("Example:", pairs[0])

# ----------------------------------------------------------------------------
# 2. Vocabularies (character level)
# ----------------------------------------------------------------------------
PAD, SOS = "<pad>", "<sos>"

src_chars = sorted({c for s, _ in pairs for c in s})
src_vocab = [PAD] + src_chars
src2idx = {c: i for i, c in enumerate(src_vocab)}

tgt_chars = sorted({c for _, t in pairs for c in t})        # digits 0-9
tgt_vocab = [PAD, SOS] + tgt_chars
tgt2idx = {c: i for i, c in enumerate(tgt_vocab)}
idx2tgt = {i: c for c, i in tgt2idx.items()}

MAX_SRC = max(len(s) for s, _ in pairs)
TGT_LEN = 8                                                  # always YYYYMMDD
print("Source vocab:", len(src_vocab), "| Target vocab:", len(tgt_vocab),
      "| max source length:", MAX_SRC)


def encode_src(s):
    """Left-pad so the last real character sits at the final time step."""
    ids = [src2idx[c] for c in s]
    return [0] * (MAX_SRC - len(ids)) + ids


def encode_tgt(t):
    return [tgt2idx[c] for c in t]


X = np.array([encode_src(s) for s, _ in pairs], dtype=np.int64)
Y = np.array([encode_tgt(t) for _, t in pairs], dtype=np.int64)

# ----------------------------------------------------------------------------
# 3. Train / validation / test split (80 / 10 / 10)
# ----------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

perm = np.random.permutation(len(X))
n_train = int(0.8 * len(X))
n_val = int(0.1 * len(X))
tr, va, te = perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]
print(f"train={len(tr)}  val={len(va)}  test={len(te)}")

# ----------------------------------------------------------------------------
# 4. Model
# ----------------------------------------------------------------------------
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


class Seq2Seq(nn.Module):
    def __init__(self, n_src, n_tgt, emb=64, hid=256):
        super().__init__()
        self.src_emb = nn.Embedding(n_src, emb, padding_idx=0)
        self.tgt_emb = nn.Embedding(n_tgt, emb, padding_idx=0)
        self.encoder = nn.LSTM(emb, hid, batch_first=True)
        self.decoder = nn.LSTM(emb, hid, batch_first=True)
        self.out = nn.Linear(hid, n_tgt)

    def encode(self, src):
        _, state = self.encoder(self.src_emb(src))           # (h, c)
        return state

    def forward(self, src, tgt_in):
        """Teacher forcing: feed the true previous digit to the decoder."""
        state = self.encode(src)
        dec_out, _ = self.decoder(self.tgt_emb(tgt_in), state)
        return self.out(dec_out)                              # (B, T, n_tgt)

    @torch.no_grad()
    def predict(self, src, length=TGT_LEN):
        """Greedy decoding: feed back the model's own previous prediction."""
        state = self.encode(src)
        tok = torch.full((src.size(0), 1), tgt2idx[SOS], device=src.device)
        outs = []
        for _ in range(length):
            dec_out, state = self.decoder(self.tgt_emb(tok), state)
            tok = self.out(dec_out).argmax(-1)                # (B, 1)
            outs.append(tok)
        return torch.cat(outs, dim=1)                         # (B, T)


def make_decoder_input(y):
    """Shift target right and put <sos> in front: 0613... -> <sos>0613..."""
    sos = torch.full((y.size(0), 1), tgt2idx[SOS], dtype=y.dtype, device=y.device)
    return torch.cat([sos, y[:, :-1]], dim=1)


def loader(idx, shuffle):
    ds = TensorDataset(torch.tensor(X[idx]), torch.tensor(Y[idx]))
    return DataLoader(ds, batch_size=64, shuffle=shuffle)


train_dl, val_dl, test_dl = loader(tr, True), loader(va, False), loader(te, False)

model = Seq2Seq(len(src_vocab), len(tgt_vocab)).to(device)
print("Parameters:", sum(p.numel() for p in model.parameters()))
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)

# ----------------------------------------------------------------------------
# 5. Evaluation helper
# ----------------------------------------------------------------------------


def evaluate(dl):
    model.eval()
    loss_sum, n = 0.0, 0
    exact, char_ok, char_total = 0, 0, 0
    with torch.no_grad():
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb, make_decoder_input(yb))
            loss_sum += criterion(logits.reshape(-1, logits.size(-1)),
                                  yb.reshape(-1)).item() * xb.size(0)
            n += xb.size(0)
            pred = model.predict(xb)                          # free-running
            exact += (pred == yb).all(dim=1).sum().item()
            char_ok += (pred == yb).sum().item()
            char_total += yb.numel()
    return loss_sum / n, exact / n, char_ok / char_total


# ----------------------------------------------------------------------------
# 6. Training loop
# ----------------------------------------------------------------------------
EPOCHS = 30
history = {"train_loss": [], "val_loss": [], "val_exact": []}
best_val, best_state = 0.0, None

for epoch in range(1, EPOCHS + 1):
    model.train()
    total, n = 0.0, 0
    for xb, yb in train_dl:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb, make_decoder_input(yb))
        loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)     # exploding gradients
        optimizer.step()
        total += loss.item() * xb.size(0)
        n += xb.size(0)

    val_loss, val_exact, val_char = evaluate(val_dl)
    history["train_loss"].append(total / n)
    history["val_loss"].append(val_loss)
    history["val_exact"].append(val_exact)
    if val_exact >= best_val:
        best_val = val_exact
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
    print(f"epoch {epoch:2d} | train loss {total / n:.4f} | val loss {val_loss:.4f} "
          f"| val exact-match {val_exact:.4f} | val char acc {val_char:.4f}")

# ----------------------------------------------------------------------------
# 7. Final test results
# ----------------------------------------------------------------------------
model.load_state_dict(best_state)
test_loss, test_exact, test_char = evaluate(test_dl)
print(f"\nTEST  loss {test_loss:.4f} | exact-match {test_exact:.4f} "
      f"| char accuracy {test_char:.4f}")

# Plot learning curves
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["val_exact"])
    ax[1].set_title("Validation exact-match accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig("training_curves.png", dpi=150)
    print("Saved training_curves.png")
except ImportError:
    pass


# ----------------------------------------------------------------------------
# 8. Try your own dates
# ----------------------------------------------------------------------------
def convert(text):
    model.eval()
    ids = [src2idx.get(c, 0) for c in text.lower()][-MAX_SRC:]
    ids = [0] * (MAX_SRC - len(ids)) + ids
    x = torch.tensor([ids], device=device)
    pred = model.predict(x)[0].tolist()
    return "".join(idx2tgt[i] for i in pred)


for d in ["feb 17, 613", "27 august 1814", "December 25, 2000", "9 May 506"]:
    print(f"{d!r:22} -> {convert(d)}")

# Show a few mistakes (if any) for the error-analysis part of a report
print("\nSome test errors:")
shown = 0
model.eval()
for i in te:
    src_txt, tgt_txt = pairs[i]
    p = convert(src_txt)
    if p != tgt_txt:
        print(f"  {src_txt!r:22} true={tgt_txt} pred={p}")
        shown += 1
        if shown >= 10:
            break
if shown == 0:
    print("  none in the shown sample")