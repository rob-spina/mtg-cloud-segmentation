"""Controllo visivo di una scena diurna e una notturna, e statistiche dei canali."""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

TAGS = ["2026112012", "2026112000"]          # giorno e notte dello stesso giorno

fig, axes = plt.subplots(2, 3, figsize=(15, 6), constrained_layout=True)
for row, tag in zip(axes, TAGS):
    ds = xr.open_zarr(f"data/zarr/{tag}.zarr")
    vis = ds.inputs.sel(channel="vis_06").values
    ir = ds.inputs.sel(channel="ir_105").values
    lab = ds.label.values.astype(float)
    lab[lab == 255] = np.nan
    vmax = np.nanpercentile(vis, 99) if np.isfinite(vis).any() else 1
    row[0].imshow(vis, cmap="gray", vmin=0, vmax=vmax)
    row[1].imshow(ir, cmap="gray_r", vmin=200, vmax=300)      # nubi fredde = bianche
    row[2].imshow(lab, cmap=ListedColormap(["#2b5c8a", "white"]), vmin=0, vmax=1)
    for ax, name in zip(row, ["VIS 0.6 um (riflettanza)", "IR 10.5 um (temperatura)",
                              "maschera nubi: blu sereno, bianco nuvoloso"]):
        ax.set_title(f"{tag[:8]} {tag[8:]} UTC - {name}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
fig.savefig("figures/sample_20261120.png", dpi=110)
print("salvato figures/sample_20261120.png\n")

print(f"{'canale':8s} | {'giorno: NaN%':>12s} {'media':>8s} | {'notte: NaN%':>12s} {'media':>8s}")
dss = [xr.open_zarr(f"data/zarr/{t}.zarr") for t in TAGS]
for c in dss[0].channel.values:
    cells = []
    for ds in dss:
        a = ds.inputs.sel(channel=c).values
        cells.append(f"{100 * np.isnan(a).mean():11.1f}% {np.nanmean(a):8.2f}")
    print(f"{c:8s} | " + " | ".join(cells))
