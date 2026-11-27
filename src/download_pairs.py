"""Scarica coppie FCI L1c (solo strisce sul Mediterraneo) + maschera nubi CLM."""
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

DAYS = [datetime(2026, 11, 12) + timedelta(days=i) for i in range(13)]
HOURS = [0, 12]
L1C, CLM = "EO:EUM:DAT:0662", "EO:EUM:DAT:0678"
CHUNKS = "*BODY*_003[0-7].nc"          # strisce 30-37: 24-55 N
LOG = Path("data/download_log.txt")


def search(coll, t):
    """Nome del prodotto del ciclo che parte all'ora t (finestra stretta T+2/T+5 min)."""
    a = (t + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M")
    b = (t + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M")
    r = subprocess.run(["eumdac", "search", "-c", coll, "--start", a, "--end", b],
                       capture_output=True, text=True)
    names = [l.strip() for l in r.stdout.splitlines() if l.strip().startswith("W_XX")]
    return names[0] if names else None


def download(coll, name, entry, dest):
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["eumdac", "download", "-c", coll, "-p", name,
                        "--entry", entry, "-o", str(dest)],
                       capture_output=True, text=True)
    return r.returncode == 0


def log(msg):
    print(msg)
    with LOG.open("a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for day in DAYS:
        for h in HOURS:
            t = day.replace(hour=h)
            tag = f"{t:%Y%m%d%H}"
            l1c_dir, clm_dir = Path(f"data/l1c/{tag}"), Path(f"data/clm/{tag}")
            if len(list(l1c_dir.rglob("*BODY*.nc"))) < 8:
                name = search(L1C, t)
                ok = name and download(L1C, name, CHUNKS, l1c_dir)
                log(f"{tag} L1c {'OK' if ok else 'ERRORE'} {name or 'non trovato'}")
            else:
                log(f"{tag} L1c gia presente")
            if not list(clm_dir.rglob("*.nc")):
                name = search(CLM, t)
                ok = name and download(CLM, name, "*.nc", clm_dir)
                log(f"{tag} CLM {'OK' if ok else 'ERRORE'} {name or 'non trovato'}")
            else:
                log(f"{tag} CLM gia presente")
