"""Canali FCI L1c + maschera nubi CLM ritagliati sul Mediterraneo, salvati in Zarr.

Uso:
  python prepare_data.py --check   # test di allineamento su una scena
  python prepare_data.py           # crea data/zarr/<tag>.zarr per tutte le scene
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import xarray as xr
from satpy import Scene

CHANNELS = ["vis_06", "nir_16", "ir_38", "wv_63", "ir_87", "ir_105", "ir_123"]
BOX = dict(lat=(30, 46), lon=(-6, 37))
CHECK_TAG = "2026112012"
VARIANT = "flipud"   # da --check: correlazione -0.70
IGNORE = 255
_KEEP = []


def load_l1c(tag):
    files = sorted(glob.glob(f"data/l1c/{tag}/**/*BODY*.nc", recursive=True))
    scn = Scene(filenames=files, reader="fci_l1c_nc")
    scn.load(CHANNELS, upper_right_corner="NE")          # nord in alto, est a destra
    res = scn.resample(scn.coarsest_area(), resampler="native")    # tutto a 2 km
    _KEEP.append(scn)        # la scena originale tiene aperti i file NetCDF
    return res


def med_window(area):
    lon, lat = area.get_lonlats()
    with np.errstate(invalid="ignore"):
        inside = ((lat >= BOX["lat"][0]) & (lat <= BOX["lat"][1])
                  & (lon >= BOX["lon"][0]) & (lon <= BOX["lon"][1]))
    rows = np.where(inside.any(axis=1))[0]
    cols = np.where(inside.any(axis=0))[0]
    return slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1), lat, lon


def load_clm(tag):
    path = sorted(glob.glob(f"data/clm/{tag}/**/*.nc", recursive=True))[0]
    with xr.open_dataset(path) as ds:
        return ds["cloud_state"].values


def orient(a, variant):
    return {"as_is": a, "flipud": a[::-1, :], "fliplr": a[:, ::-1], "both": a[::-1, ::-1]}[variant]


def to_label(cs):
    lab = np.full(cs.shape, IGNORE, dtype=np.uint8)
    lab[cs == 1] = 0
    lab[(cs == 2) | (cs == 3)] = 1
    return lab


def check():
    scn = load_l1c(CHECK_TAG)
    area = scn["ir_105"].attrs["area"]
    rs, cs, _, _ = med_window(area)
    bt = scn["ir_105"].isel(y=rs, x=cs).values
    clm = load_clm(CHECK_TAG)
    print(f"griglia L1c {area.shape}, maschera {clm.shape}")
    print(f"finestra Mediterraneo: righe {rs.start}-{rs.stop}, colonne {cs.start}-{cs.stop}")
    for v in ["as_is", "flipud", "fliplr", "both"]:
        lab = to_label(orient(clm, v))[rs, cs]
        m = np.isfinite(bt) & (lab != IGNORE)
        r = np.corrcoef(bt[m], lab[m])[0, 1]
        print(f"{v:8s} correlazione BT 10.5 um ~ nuvoloso: {r:+.2f}   ({m.sum():,} pixel)")


def build_all():
    if VARIANT is None:
        raise SystemExit("Imposta VARIANT in cima allo script dopo aver lanciato --check")
    tags = sorted(p.name for p in Path("data/l1c").iterdir() if p.is_dir())
    out = Path("data/zarr")
    out.mkdir(parents=True, exist_ok=True)
    rs = None
    for tag in tags:
        dest = out / f"{tag}.zarr"
        if dest.exists():
            print(f"{tag}: gia presente")
            continue
        scn = load_l1c(tag)
        if rs is None:
            rs, cs, lat, lon = med_window(scn["ir_105"].attrs["area"])
            lat_c, lon_c = lat[rs, cs].astype("float32"), lon[rs, cs].astype("float32")
        X = np.stack([scn[c].isel(y=rs, x=cs).values.astype("float32") for c in CHANNELS])
        lab = to_label(orient(load_clm(tag), VARIANT))[rs, cs]
        ds = xr.Dataset(
            {"inputs": (("channel", "row", "col"), X), "label": (("row", "col"), lab)},
            coords={"channel": CHANNELS,
                    "lat": (("row", "col"), lat_c), "lon": (("row", "col"), lon_c)},
            attrs={"time": f"{tag[:8]} {tag[8:]}:00 UTC",
                   "label_values": "0 clear, 1 cloudy (cloud_state 2-3), 255 ignore"})
        ds.to_zarr(dest, mode="w")
        valid = lab != IGNORE
        print(f"{tag}: {X.shape}, nuvoloso {(lab[valid] == 1).mean():.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    check() if args.check else build_all()
