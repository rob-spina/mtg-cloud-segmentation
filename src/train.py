"""Addestra una piccola U-Net che riproduce la maschera nubi FCI dai canali L1c."""
import argparse
import json
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xarray as xr

TRAIN_DAYS = [f"202611{d:02d}" for d in range(12, 21)]
VAL_DAYS = ["20261121"]
TEST_DAYS = ["20261122", "20261123", "20261124"]
TILE, BATCH, LR, BASE, SEED, IGNORE = 256, 8, 1e-3, 32, 0, 255


def scenes(days):
    return sorted(str(p) for d in days for p in Path("data/zarr").glob(f"{d}*.zarr"))


def load(path):
    ds = xr.open_zarr(path)
    return ds.inputs.values.astype("float32"), ds.label.values


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class UNet(nn.Module):
    def __init__(self, cin, base=32, ncls=2):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([block(cin, c[0]), block(c[0], c[1]), block(c[1], c[2])])
        self.mid = block(c[2], c[3])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[3], c[2], 2, 2),
                                 nn.ConvTranspose2d(c[2], c[1], 2, 2),
                                 nn.ConvTranspose2d(c[1], c[0], 2, 2)])
        self.dec = nn.ModuleList([block(c[3], c[2]), block(c[2], c[1]), block(c[1], c[0])])
        self.head = nn.Conv2d(c[0], ncls, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, s in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def sample(X, Y, rng):
    """Una tile casuale 256x256 con almeno meta dei pixel validi, con capovolgimenti casuali."""
    while True:
        i = rng.integers(len(X))
        r = rng.integers(0, Y[i].shape[0] - TILE + 1)
        c = rng.integers(0, Y[i].shape[1] - TILE + 1)
        y = Y[i][r:r + TILE, c:c + TILE]
        if (y != IGNORE).mean() < 0.5:
            continue
        x = X[i][:, r:r + TILE, c:c + TILE]
        if rng.random() < 0.5:
            x, y = x[:, :, ::-1], y[:, ::-1]
        if rng.random() < 0.5:
            x, y = x[:, ::-1, :], y[::-1, :]
        return np.ascontiguousarray(x), np.ascontiguousarray(y)


@torch.no_grad()
def predict(model, x, dev):
    """Previsione su una scena intera, a tile 256x256 (bordi riempiti con zeri)."""
    C, H, W = x.shape
    Hp, Wp = -(-H // TILE) * TILE, -(-W // TILE) * TILE
    xp = np.zeros((C, Hp, Wp), np.float32)
    xp[:, :H, :W] = x
    out = np.zeros((Hp, Wp), np.uint8)
    model.eval()
    for r in range(0, Hp, TILE):
        for c in range(0, Wp, TILE):
            t = torch.from_numpy(xp[None, :, r:r + TILE, c:c + TILE]).to(dev)
            out[r:r + TILE, c:c + TILE] = model(t).argmax(1)[0].cpu().numpy()
    return out[:H, :W]


def scores(preds, labels):
    """IoU, recall, precision e accuratezza della classe 'nuvoloso', sommando i pixel di tutte le scene."""
    tp = fp = fn = tn = 0
    for p, y in zip(preds, labels):
        m = y != IGNORE
        p, t = p[m] == 1, y[m] == 1
        tp += (p & t).sum(); fp += (p & ~t).sum(); fn += (~p & t).sum(); tn += (~p & ~t).sum()
    return dict(iou=tp / (tp + fp + fn), recall=tp / (tp + fn),
                precision=tp / (tp + fp), accuracy=(tp + tn) / (tp + fp + fn + tn))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--steps", type=int, default=100, help="batch per epoca")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    dev = get_device()
    tr, va = scenes(TRAIN_DAYS), scenes(VAL_DAYS)
    print(f"device {dev} | scene: train {len(tr)}, val {len(va)}, test {len(scenes(TEST_DAYS))}")

    channels = list(xr.open_zarr(tr[0]).channel.values)
    Xtr, Ytr = map(list, zip(*[load(p) for p in tr]))
    mean = np.mean([x.mean(axis=(1, 2)) for x in Xtr], axis=0)
    std = np.sqrt(np.mean([(x ** 2).mean(axis=(1, 2)) for x in Xtr], axis=0) - mean ** 2)
    Path("results").mkdir(exist_ok=True)
    json.dump({"channels": channels, "mean": mean.tolist(), "std": std.tolist()},
              open("results/norm.json", "w"), indent=1)

    def nrm(x):
        return ((x - mean[:, None, None]) / std[:, None, None]).astype("float32")

    Xtr = [nrm(x) for x in Xtr]
    Xva, Yva = map(list, zip(*[load(p) for p in va]))
    Xva = [nrm(x) for x in Xva]

    model = UNet(len(channels), BASE).to(dev)
    print(f"parametri: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(ignore_index=IGNORE)

    mlflow.set_experiment("fci-cloud-mask-unet")
    best = -1.0
    with mlflow.start_run():
        mlflow.log_params(dict(tile=TILE, batch=BATCH, lr=LR, base=BASE, epochs=args.epochs,
                               steps=args.steps, channels=",".join(channels),
                               train_days=f"{TRAIN_DAYS[0]}-{TRAIN_DAYS[-1]}", val_days=",".join(VAL_DAYS)))
        for ep in range(1, args.epochs + 1):
            model.train()
            t0, tot = time.time(), 0.0
            for _ in range(args.steps):
                xb, yb = zip(*[sample(Xtr, Ytr, rng) for _ in range(BATCH)])
                xb = torch.from_numpy(np.stack(xb)).to(dev)
                yb = torch.from_numpy(np.stack(yb).astype("int64")).to(dev)
                loss = loss_fn(model(xb), yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            sched.step()
            s = scores([predict(model, x, dev) for x in Xva], Yva)
            mlflow.log_metrics({"train_loss": tot / args.steps, **{f"val_{k}": float(v) for k, v in s.items()}}, step=ep)
            print(f"epoca {ep:2d}  loss {tot / args.steps:.3f}  val IoU {s['iou']:.3f}  "
                  f"recall {s['recall']:.3f}  precision {s['precision']:.3f}  ({time.time() - t0:.0f} s)")
            if s["iou"] > best:
                best = s["iou"]
                torch.save(model.state_dict(), "results/unet_best.pt")
        mlflow.log_metric("best_val_iou", float(best))
        mlflow.log_artifact("results/norm.json")
    print(f"migliore IoU di validazione: {best:.3f}  -> results/unet_best.pt")
