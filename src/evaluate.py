"""Valutazione sulle scene di test: U-Net contro una soglia sulla temperatura a 10.5 um."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import ListedColormap
from scipy import ndimage

from train import IGNORE, TEST_DAYS, TRAIN_DAYS, UNet, get_device, load, predict, scenes, scores

dev = get_device()
norm = json.load(open("results/norm.json"))
CH, MEAN, STD = norm["channels"], np.array(norm["mean"]), np.array(norm["std"])
I105 = CH.index("ir_105")
model = UNet(len(CH))
model.load_state_dict(torch.load("results/unet_best.pt", map_location=dev))
model.to(dev)


def best_threshold(paths, ts=np.arange(220.0, 295.0, 1.0)):
    """Soglia di temperatura che massimizza l'IoU sulle scene di addestramento."""
    tp, fp, fn = np.zeros(len(ts)), np.zeros(len(ts)), np.zeros(len(ts))
    for p in paths:
        x, y = load(p)
        m = y != IGNORE
        bt, t = x[I105][m], y[m] == 1
        for k, T in enumerate(ts):
            pr = bt < T
            tp[k] += (pr & t).sum(); fp[k] += (pr & ~t).sum(); fn[k] += (~pr & t).sum()
    iou = tp / (tp + fp + fn)
    return ts[iou.argmax()], iou.max()


def only(y, mask):
    yy = y.copy()
    yy[~mask] = IGNORE
    return yy


if __name__ == "__main__":
    T, iou_tr = best_threshold(scenes(TRAIN_DAYS))
    print(f"soglia migliore sulle scene di addestramento: {T:.0f} K (IoU {iou_tr:.3f})\n")

    rows, keep = [], {}
    test = scenes(TEST_DAYS)
    data = {"unet": [], "soglia": [], "label": [], "hour": [], "edge": []}
    for p in test:
        x, y = load(p)
        tag = p.split("/")[-1][:10]
        data["unet"].append(predict(model, ((x - MEAN[:, None, None]) / STD[:, None, None]).astype("float32"), dev))
        data["soglia"].append((x[I105] < T).astype(np.uint8))
        data["label"].append(y)
        data["hour"].append(tag[8:])
        cloud = y == 1
        edge = ndimage.binary_dilation(cloud, iterations=2) & ~ndimage.binary_erosion(cloud, iterations=2)
        data["edge"].append(edge)
        keep[tag] = (x[I105], y, data["unet"][-1])

    subsets = {"tutte": lambda i: np.ones_like(data["label"][i], bool),
               "giorno (12 UTC)": lambda i: np.full(data["label"][i].shape, data["hour"][i] == "12"),
               "notte (00 UTC)": lambda i: np.full(data["label"][i].shape, data["hour"][i] == "00"),
               "bordi delle nubi": lambda i: data["edge"][i],
               "interno": lambda i: ~data["edge"][i]}
    for sname, sel in subsets.items():
        labels = [only(data["label"][i], sel(i)) for i in range(len(test))]
        for method in ["unet", "soglia"]:
            s = scores(data[method], labels)
            rows.append({"insieme": sname, "metodo": method, **{k: round(float(v), 3) for k, v in s.items()}})
    df = pd.DataFrame(rows)
    df.to_csv("results/test_scores.csv", index=False)
    print(df.to_string(index=False))

    tag = "2026112212"
    bt, y, pr = keep[tag]
    err = np.full(y.shape, 0, np.uint8)                       # 0 corretto
    err[(pr == 1) & (y == 0)] = 1                             # nube inventata
    err[(pr == 0) & (y == 1)] = 2                             # nube mancata
    err = err.astype(float)
    err[y == IGNORE] = np.nan
    lab = y.astype(float); lab[y == IGNORE] = np.nan
    fig, ax = plt.subplots(2, 2, figsize=(14, 6.4), constrained_layout=True)
    clouds = ListedColormap(["#2b5c8a", "white"])
    ax[0, 0].imshow(bt, cmap="gray_r", vmin=200, vmax=300); ax[0, 0].set_title("IR 10.5 um (nubi fredde = bianche)")
    ax[0, 1].imshow(lab, cmap=clouds, vmin=0, vmax=1); ax[0, 1].set_title("Maschera nubi EUMETSAT (riferimento)")
    ax[1, 0].imshow(pr, cmap=clouds, vmin=0, vmax=1); ax[1, 0].set_title("Previsione U-Net")
    ax[1, 1].imshow(err, cmap=ListedColormap(["#d9d9d9", "#f47230", "#257de0"]), vmin=0, vmax=2)
    ax[1, 1].set_title("Errori: arancione = nube inventata, blu = nube mancata")
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"Scena di test {tag[:8]} {tag[8:]} UTC")
    fig.savefig(f"figures/test_{tag}.png", dpi=110)
    print(f"\nsalvato figures/test_{tag}.png")
