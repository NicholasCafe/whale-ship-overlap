"""Shrink AccessAIS CSVs for upload.
Usage:  python3 shrink_ais.py <input .csv or folder of .csv> <output folder>
Keeps one position per vessel per 5 minutes, drops stationary vessels (< 0.5 knots) and
pleasure/sailing craft (AIS types 36, 37), keeps only the columns the analysis uses,
and writes one gzipped CSV per month. Needs pandas only."""
import sys, os, glob
import pandas as pd

SRC, OUT = sys.argv[1], sys.argv[2]
BIN = "5min"          # keep the first position per vessel in each 5-minute bin
MIN_SOG = 0.5         # knots; below this a vessel is moored/anchored, not transiting
DROP_TYPES = {36, 37} # sailing, pleasure craft

ALIAS = {"basedatetime": "time", "timestamp": "time", "datetime": "time", "mmsi": "mmsi",
         "lat": "lat", "latitude": "lat", "lon": "lon", "long": "lon", "longitude": "lon",
         "sog": "sog", "cog": "cog", "heading": "heading", "vesseltype": "vtype",
         "length": "length", "width": "width", "draft": "draft"}
norm = lambda c: c.strip().lower().replace("_", "").replace(" ", "")

files = sorted(glob.glob(os.path.join(SRC, "**", "*.csv"), recursive=True)) if os.path.isdir(SRC) else [SRC]
if not files: sys.exit("No CSV files found")
os.makedirs(OUT, exist_ok=True)
parts, n_in, shown = [], 0, False
for f in files:
    for ch in pd.read_csv(f, chunksize=500_000, low_memory=False):
        if not shown:
            print("Columns found:", list(ch.columns)); shown = True
        ch = ch.rename(columns={c: ALIAS[norm(c)] for c in ch.columns if norm(c) in ALIAS})
        ch = ch[[c for c in ch.columns if c in set(ALIAS.values())]]
        for need in ("time", "mmsi", "lat", "lon"):
            if need not in ch.columns: sys.exit(f"Missing required column: {need}")
        n_in += len(ch)
        ch["time"] = pd.to_datetime(ch["time"], errors="coerce")
        ch = ch.dropna(subset=["time", "lat", "lon"])
        if "sog" in ch.columns: ch = ch[pd.to_numeric(ch["sog"], errors="coerce") >= MIN_SOG]
        if "vtype" in ch.columns: ch = ch[~pd.to_numeric(ch["vtype"], errors="coerce").isin(DROP_TYPES)]
        ch["bin"] = ch["time"].dt.floor(BIN)
        parts.append(ch.drop_duplicates(["mmsi", "bin"]))
df = pd.concat(parts, ignore_index=True).drop_duplicates(["mmsi", "bin"]).sort_values(["mmsi", "time"]).drop(columns="bin")
print(f"rows in: {n_in:,}   rows kept: {len(df):,}")
for (y, m), g in df.groupby([df.time.dt.year, df.time.dt.month]):
    p = os.path.join(OUT, f"ais_{y}_{m:02d}.csv.gz"); g.to_csv(p, index=False, compression="gzip")
    print(p, f"{os.path.getsize(p)/1e6:.1f} MB", f"{len(g):,} rows")
