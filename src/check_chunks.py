import glob
import numpy as np
from satpy import Scene

files = sorted(glob.glob("data/l1c/**/*BODY*.nc", recursive=True))
print(len(files), "file")
scn = Scene(filenames=files, reader="fci_l1c_nc")
scn.load(["ir_105"])
data = scn["ir_105"].values
lon, lat = scn["ir_105"].attrs["area"].get_lonlats()
ok = np.isfinite(data) & np.isfinite(lat)
print(f"pixel con dati: {ok.sum():,}")
print(f"latitudini con dati:  {lat[ok].min():.1f} - {lat[ok].max():.1f}")
# copertura sul meridiano 0-37 E, dove sta il Mediterraneo
med = ok & (lon >= -6) & (lon <= 37)
print(f"latitudini con dati tra 6W e 37E: {lat[med].min():.1f} - {lat[med].max():.1f}")
