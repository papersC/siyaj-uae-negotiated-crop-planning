"""Download public NASA POWER daily climate data for six UAE agricultural areas."""
import json, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AREAS = [
    ("Al Ain", 24.20, 55.70),
    ("Al Khatam", 24.15, 55.10),
    ("Liwa", 23.13, 53.75),
    ("Al Dhaid", 25.28, 55.88),
    ("Fujairah", 25.12, 56.30),
    ("Ras Al Khaimah", 25.75, 55.95),
]

def fetch(item):
    i, (name, lat, lon) = item
    params = dict(parameters="T2M,T2M_MAX,PRECTOTCORR,RH2M", community="AG",
                  longitude=lon, latitude=lat, start="20150101", end="20241231", format="JSON")
    for a in range(4):
        try:
            r = requests.get("https://power.larc.nasa.gov/api/temporal/daily/point", params=params, timeout=120)
            r.raise_for_status()
            break
        except Exception:
            if a == 3: raise
            time.sleep(2**a)
    p = r.json()["properties"]["parameter"]
    df = pd.DataFrame({k: pd.Series(v) for k, v in p.items()})
    df.index = pd.to_datetime(df.index, format="%Y%m%d")
    df = df.replace(-999, np.nan)
    rows = []
    # Four successive seasons within an agricultural year: Oct-Dec, Jan-Feb, Mar-Apr, May-Jun.
    seasons = [("Oct-Dec", [10,11,12]), ("Jan-Feb",[1,2]), ("Mar-Apr",[3,4]), ("May-Jun",[5,6])]
    for y in range(2015, 2024):
        for s, (label, months) in enumerate(seasons):
            yy = y if s == 0 else y + 1
            d = df[(df.index.year == yy) & (df.index.month.isin(months))]
            rows.append(dict(area=i, name=name, ag_year=y, season=s, label=label,
                             temp=d.T2M.mean(), tmax=d.T2M_MAX.mean(),
                             rain=d.PRECTOTCORR.sum(), rh=d.RH2M.mean()))
    print("downloaded", name, flush=True)
    return rows

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        rows = [r for part in ex.map(fetch, enumerate(AREAS)) for r in part]
    out = pd.DataFrame(rows)
    assert not out.isna().any().any()
    path = DATA / "uae_climate_seasons.csv"
    out.to_csv(path, index=False, float_format="%.4f")
    meta = dict(source="NASA POWER daily point API, AG community",
                url="https://power.larc.nasa.gov/api/temporal/daily/point",
                areas=AREAS, retrieved=time.strftime("%Y-%m-%d"),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (DATA/"metadata.json").write_text(json.dumps(meta, indent=2))
