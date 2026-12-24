"""Whale-side pipeline: clean Argos fixes -> regularize -> behavior states -> whale-use density.
Usage: python3 -I whale_pipeline.py <argos_csv> <outdir>
Only needs pandas, numpy, scipy, scikit-learn, matplotlib."""
import sys, json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.mixture import GaussianMixture
from matplotlib.path import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV, OUT = sys.argv[1], sys.argv[2]
import os; os.makedirs(OUT, exist_ok=True)
BOX = dict(lat0=33.8, lat1=34.6, lon0=-120.7, lon1=-119.0)   # study box
MONTHS = range(6, 12)                                        # June-November
STEP_H, MAXGAP_H = 6.0, 72.0
VMAX, SLACK = 20.0, 3.0                                       # km/h, km
CELL = 2000.0                                                 # m
BW = 10000.0                                                  # m (kernel sd)
R = 6371.0088
stats = {}

# ---------- geometry ----------
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

def bearing(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    y = np.sin(lo2-lo1)*np.cos(la2)
    x = np.cos(la1)*np.sin(la2) - np.sin(la1)*np.cos(la2)*np.cos(lo2-lo1)
    return np.degrees(np.arctan2(y, x))

# NAD83 / California Albers (EPSG:3310), GRS80
A_, F_ = 6378137.0, 1/298.257222101
E2 = F_*(2-F_); E = np.sqrt(E2)
def _m(p): s = np.sin(p); return np.cos(p)/np.sqrt(1-E2*s*s)
def _q(p):
    s = np.sin(p)
    return (1-E2)*(s/(1-E2*s*s) - (1/(2*E))*np.log((1-E*s)/(1+E*s)))
_p1, _p2 = np.radians(34.0), np.radians(40.5)
_n = (_m(_p1)**2-_m(_p2)**2)/(_q(_p2)-_q(_p1))
_C = _m(_p1)**2 + _n*_q(_p1)
_rho0 = A_*np.sqrt(_C-_n*_q(0.0))/_n
def albers(lon, lat):
    p = np.radians(lat); th = _n*np.radians(lon+120.0)
    rho = A_*np.sqrt(_C-_n*_q(p))/_n
    return rho*np.sin(th), _rho0-rho*np.cos(th)-4000000.0

# ---------- 1. clean ----------
d = pd.read_csv(CSV, low_memory=False)
d["t"] = pd.to_datetime(d["timestamp"])
d = d.rename(columns={"location-lat": "lat", "location-long": "lon", "individual-local-identifier": "whale",
                      "argos:lc": "lc"})
stats["raw_rows"] = len(d); stats["whales_raw"] = int(d.whale.nunique())
d = d[d["sensor-type"] != "gps"]; stats["after_drop_deploy_points"] = len(d)
d = d[d["visible"] == True]; stats["after_drop_flagged_outliers"] = len(d)
d["lc"] = d["lc"].astype(str)
d = d[d.lc.isin(["3", "2", "1", "0", "A"])]; stats["after_lc_filter_A_to_3"] = len(d)
d = d.sort_values(["whale", "t"]).drop_duplicates(["whale", "t"]).reset_index(drop=True)

def pick_drop(g):
    # first pair (i,i+1) with excess speed: drop whichever point removal fixes the neighbouring pair
    la, lo, t = g.lat.values, g.lon.values, g.t.values.astype("datetime64[s]").astype(np.int64)/3600.0
    dist = hav(la[:-1], lo[:-1], la[1:], lo[1:]); dt = np.diff(t)
    v = np.maximum(dist-SLACK, 0)/np.maximum(dt, 1e-3)
    bad = np.where(v > VMAX)[0]
    if len(bad) == 0: return None
    i = bad[0]
    if i+2 < len(g):                       # does dropping i+1 make (i, i+2) acceptable?
        dd = hav(la[i], lo[i], la[i+2], lo[i+2]); tt = max(t[i+2]-t[i], 1e-3)
        if max(dd-SLACK, 0)/tt <= VMAX: return i+1
        return i
    return i+1
def speed_filter(g):
    g = g.reset_index(drop=True)
    while len(g) >= 3:
        k = pick_drop(g)
        if k is None: break
        g = g.drop(index=k).reset_index(drop=True)
    return g
d = pd.concat([speed_filter(g) for _, g in d.groupby("whale")], ignore_index=True)
stats["after_speed_filter"] = len(d); stats["whales_after_cleaning"] = int(d.whale.nunique())
d[["whale", "t", "lat", "lon", "lc"]].to_csv(f"{OUT}/cleaned_fixes.csv", index=False)

# ---------- 2. regularize to 6 h ----------
def regularize(g):
    t = g.t.values.astype("datetime64[s]").astype(np.int64)/3600.0
    cut = np.where(np.diff(t) > MAXGAP_H)[0]+1
    rows = []
    for si, s in enumerate(np.split(np.arange(len(g)), cut)):
        if len(s) < 2: continue
        ts = t[s]; grid = np.arange(np.ceil(ts[0]/STEP_H)*STEP_H, ts[-1]+1e-9, STEP_H)
        if len(grid) < 4: continue
        rows.append(pd.DataFrame({"whale": g.whale.iloc[0], "seg": si, "th": grid,
                                  "lat": np.interp(grid, ts, g.lat.values[s]),
                                  "lon": np.interp(grid, ts, g.lon.values[s])}))
    return pd.concat(rows) if rows else None
reg = pd.concat([r for r in (regularize(g) for _, g in d.groupby("whale")) if r is not None], ignore_index=True)
reg["t"] = pd.to_datetime(reg.th*3600, unit="s")
stats["regular_points"] = len(reg); stats["regular_segments"] = int(reg.groupby(["whale", "seg"]).ngroups)

# ---------- 3. behavior states from OBSERVED fixes (no interpolation) ----------
# Interpolated points are collinear inside long gaps (turning angle = 0), so states are classified on real fixes only,
# thinned to >= 6 h apart; interpolated 6-h points then inherit the state of the observed step they fall in.
MINSTEP_H = 6.0
def thin(g):
    tt = g.t.values.astype("datetime64[s]").astype(np.int64)/3600.0
    keep = [0]
    for i in range(1, len(g)):
        if tt[i]-tt[keep[-1]] >= MINSTEP_H: keep.append(i)
    return g.iloc[keep]
rows = []
for w, g in d.groupby("whale"):
    g = thin(g.reset_index(drop=True))
    if len(g) < 4: continue
    la, lo = g.lat.values, g.lon.values; th = g.t.values.astype("datetime64[s]").astype(np.int64)/3600.0
    dt = np.diff(th); dist = hav(la[:-1], lo[:-1], la[1:], lo[1:]); hd = bearing(la[:-1], lo[:-1], la[1:], lo[1:])
    ta = np.abs((np.diff(hd)+180) % 360 - 180); okstep = dt <= MAXGAP_H
    for k in range(len(dt)):
        if not okstep[k]: continue
        tl = []
        if k >= 1 and okstep[k-1]: tl.append(ta[k-1])
        if k+1 < len(dt) and okstep[k+1]: tl.append(ta[k])
        rows.append(dict(whale=w, t0=th[k], t1=th[k+1], dt=dt[k], speed=dist[k]/dt[k], turn=np.mean(tl) if tl else np.nan))
steps = pd.DataFrame(rows)
stats["observed_steps"] = len(steps); stats["step_dt_h_quantiles"] = steps.dt.quantile([.1, .5, .9]).round(1).to_dict()
v = steps.turn.notna(); X = np.c_[np.log(steps.loc[v, "speed"].values+0.05), steps.loc[v, "turn"].values]
mu, sd = X.mean(0), X.std(0)
gmm = GaussianMixture(2, covariance_type="full", n_init=10, random_state=0).fit((X-mu)/sd)
lab = gmm.predict((X-mu)/sd)
sp_v, tn_v = steps.loc[v, "speed"].values, steps.loc[v, "turn"].values
ars_comp = int(np.argmax([tn_v[lab == k].mean() - 0.0 for k in (0, 1)]))   # ARS = the more tortuous cluster
steps.loc[v, "ars"] = (lab == ars_comp).astype(float)
steps = steps.sort_values(["whale", "t0"]).reset_index(drop=True)
steps["ars"] = steps.groupby("whale").ars.transform(lambda s: s.rolling(3, center=True, min_periods=1).median().round())
steps["state"] = np.where(steps.ars == 1, "ARS", np.where(steps.ars == 0, "transit", "NA"))
for nm in ("ARS", "transit"):
    m = steps.state == nm
    stats[f"cluster_{nm}"] = dict(steps=int(m.sum()), share=round(float(m.mean()), 3),
        speed_kmh_median=round(float(steps.speed[m].median()), 2), speed_kmh_p10_p90=[round(float(steps.speed[m].quantile(.1)), 2), round(float(steps.speed[m].quantile(.9)), 2)],
        turn_deg_median=round(float(steps.turn[m].median()), 1), turn_deg_p10_p90=[round(float(steps.turn[m].quantile(.1)), 1), round(float(steps.turn[m].quantile(.9)), 1)])
steps["state_rule"] = np.where(steps.turn.isna(), "NA", np.where((steps.speed < 2.0) & (steps.turn > 90.0), "ARS", "transit"))
steps.to_csv(f"{OUT}/observed_steps_with_state.csv", index=False)
for col in ("state", "state_rule"):
    reg[col] = "NA"
    for w, g in reg.groupby("whale"):
        st = steps[(steps.whale == w) & (steps[col] != "NA")]
        if st.empty: continue
        idx = np.searchsorted(st.t0.values, g.th.values, side="right")-1
        okp = (idx >= 0)
        idx2 = np.clip(idx, 0, None); okp &= g.th.values <= st.t1.values[idx2]
        reg.loc[g.index[okp], col] = st[col].values[idx2[okp]]
stats["rule_ars_share_all_steps"] = round(float((steps.state_rule == "ARS").sum()/(steps.state_rule != "NA").sum()), 3)
stats["state_counts_all"] = reg.state.value_counts().to_dict()
reg.to_csv(f"{OUT}/regular_steps_with_state.csv", index=False)

# ---------- 4. restrict to study box + season ----------
inb = reg[(reg.lat.between(BOX["lat0"], BOX["lat1"])) & (reg.lon.between(BOX["lon0"], BOX["lon1"])) &
          reg.t.dt.month.isin(MONTHS) & (reg.state != "NA")].copy()
stats["box_points"] = len(inb); stats["box_whales"] = int(inb.whale.nunique())
stats["box_state_counts"] = inb.state.value_counts().to_dict()
stats["box_ars_share"] = round(float((inb.state == "ARS").mean()), 3)
stats["box_ars_share_rule"] = round(float((inb[inb.state_rule != "NA"].state_rule == "ARS").mean()), 3)
stats["box_ars_share_by_month"] = inb.groupby(inb.t.dt.month).apply(lambda g: round(float((g.state == "ARS").mean()), 2)).to_dict()
stats["box_points_by_month"] = inb.t.dt.month.value_counts().sort_index().to_dict()
stats["box_hours_per_whale_median"] = float(inb.groupby("whale").size().median()*STEP_H)
stats["box_share_top_whale_points"] = round(float(inb.whale.value_counts(normalize=True).iloc[0]), 3)
inb["x"], inb["y"] = albers(inb.lon.values, inb.lat.values)

# ---------- 5. grid, kernel density ----------
edge_lon = np.r_[np.linspace(BOX["lon0"], BOX["lon1"], 200), np.full(100, BOX["lon1"]), np.linspace(BOX["lon1"], BOX["lon0"], 200), np.full(100, BOX["lon0"])]
edge_lat = np.r_[np.full(200, BOX["lat0"]), np.linspace(BOX["lat0"], BOX["lat1"], 100), np.full(200, BOX["lat1"]), np.linspace(BOX["lat1"], BOX["lat0"], 100)]
bx, by = albers(edge_lon, edge_lat); boxpath = Path(np.c_[bx, by])
x0, x1 = np.floor(bx.min()/CELL)*CELL, np.ceil(bx.max()/CELL)*CELL
y0, y1 = np.floor(by.min()/CELL)*CELL, np.ceil(by.max()/CELL)*CELL
gx = np.arange(x0+CELL/2, x1, CELL); gy = np.arange(y0+CELL/2, y1, CELL)
GX, GY = np.meshgrid(gx, gy); inside = boxpath.contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
stats["grid"] = dict(ncols=len(gx), nrows=len(gy), cell_m=CELL, cells_inside_box=int(inside.sum()))
# lat/lon of cell centres via lookup
LL = np.array([(la, lo) for la in np.arange(33.6, 34.8, 0.004) for lo in np.arange(-120.9, -118.8, 0.004)])
px, py = albers(LL[:, 1], LL[:, 0]); tree = cKDTree(np.c_[px, py])
_, ii = tree.query(np.c_[GX.ravel(), GY.ravel()]); cell_lat = LL[ii, 0].reshape(GX.shape); cell_lon = LL[ii, 1].reshape(GX.shape)

def kde(df, bw=BW, whale_weighted=False, cell=CELL):
    if len(df) == 0: return np.zeros_like(GX)
    w = np.ones(len(df)) if not whale_weighted else 1.0/df.groupby("whale").whale.transform("size").values
    px_, py_ = df.x.values, df.y.values
    out = np.zeros(GX.size); cx, cy = GX.ravel(), GY.ravel()
    for k in range(0, len(cx), 800):
        dx = cx[k:k+800, None]-px_[None, :]; dy = cy[k:k+800, None]-py_[None, :]
        out[k:k+800] = (w[None, :]*np.exp(-(dx*dx+dy*dy)/(2*bw*bw))).sum(1)/(2*np.pi*bw*bw)
    out = out.reshape(GX.shape); out[~inside] = np.nan
    return out/np.nansum(out)          # relative use: sums to 1 over cells inside the box

surf = {"all": kde(inb), "ars": kde(inb[inb.state == "ARS"]), "ars_rule": kde(inb[inb.state_rule == "ARS"])}
# sensitivity
sens = {}
for nm, df in (("all", inb), ("ars", inb[inb.state == "ARS"])):
    base = surf[nm]; m = inside
    for bw in (5000, 20000):
        sens[f"{nm}_bw{bw//1000}km_vs_10km"] = round(float(spearmanr(base[m], kde(df, bw=bw)[m])[0]), 3)
    sens[f"{nm}_whale_weighted_vs_time_weighted"] = round(float(spearmanr(base[m], kde(df, whale_weighted=True)[m])[0]), 3)
sens["ars_vs_all_surface"] = round(float(spearmanr(surf["all"][inside], surf["ars"][inside])[0]), 3)
sens["ars_rule_vs_all_surface"] = round(float(spearmanr(surf["all"][inside], surf["ars_rule"][inside])[0]), 3)
def top(S): return (S >= np.nanpercentile(S[inside], 90)) & inside
for nm in ("ars", "ars_rule"):
    a_, b_ = top(surf["all"]), top(surf[nm]); sens[f"top10pct_overlap_jaccard_all_vs_{nm}"] = round(float((a_ & b_).sum()/(a_ | b_).sum()), 3)
stats["sensitivity_spearman"] = sens
# hotspots
hot = {}
for nm in ("all", "ars", "ars_rule"):
    S = surf[nm]; thr = np.nanpercentile(S[inside], 90); h = (S >= thr) & inside
    hot[nm] = dict(cells=int(h.sum()), share_of_use_in_top10pct_cells=round(float(np.nansum(S[h])), 3),
                   lat_range=[round(float(cell_lat[h].min()), 3), round(float(cell_lat[h].max()), 3)],
                   lon_range=[round(float(cell_lon[h].min()), 3), round(float(cell_lon[h].max()), 3)],
                   peak_cell_latlon=[round(float(cell_lat[np.nanargmax(np.where(inside, S, np.nan)) // 1 if False else np.unravel_index(np.nanargmax(S), S.shape)]), 3),
                                     round(float(cell_lon[np.unravel_index(np.nanargmax(S), S.shape)]), 3)])
stats["hotspots_top10pct"] = hot

# ---------- 6. write ESRI ASCII grids (+ .prj, EPSG:3310) ----------
PRJ = ('PROJCS["NAD_1983_California_(Teale)_Albers",GEOGCS["GCS_North_American_1983",DATUM["D_North_American_1983",'
       'SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
       'PROJECTION["Albers"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",-4000000.0],'
       'PARAMETER["Central_Meridian",-120.0],PARAMETER["Standard_Parallel_1",34.0],PARAMETER["Standard_Parallel_2",40.5],'
       'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')
def write_asc(S, name):
    with open(f"{OUT}/{name}.asc", "w") as f:
        f.write(f"ncols {len(gx)}\nnrows {len(gy)}\nxllcorner {x0}\nyllcorner {y0}\ncellsize {CELL}\nNODATA_value -9999\n")
        for row in np.flipud(np.nan_to_num(S, nan=-9999.0)): f.write(" ".join(f"{v:.6g}" for v in row)+"\n")
    open(f"{OUT}/{name}.prj", "w").write(PRJ)
write_asc(surf["all"], "whale_use_all_2km"); write_asc(surf["ars"], "whale_use_ars_2km"); write_asc(surf["ars_rule"], "whale_use_ars_rule_2km")

# ---------- 7. figures ----------
def pt(a, b, c, e): return (-(c+e/60.0), a+b/60.0)
sep = [pt(34,20.90,120,30.16), pt(34,4.00,119,15.96), pt(33,44.90,118,35.75), pt(33,43.20,118,36.95), pt(34,2.20,119,17.46), pt(34,18.90,120,30.96)]
nw_o = [pt(34,21.80,120,29.96), pt(34,4.80,119,15.16), pt(33,45.80,118,35.15)]
se_o = [pt(33,42.30,118,37.55), pt(34,1.40,119,18.26), pt(34,18.00,120,31.16)]
lanes = [nw_o+[sep[2], sep[1], sep[0]], se_o+[sep[5], sep[4], sep[3]]]
def proj_km(lon, lat): a, b = albers(np.asarray(lon, float), np.asarray(lat, float)); return (a-x0)/1000, (b-y0)/1000
def decorate(ax, lbl=True):
    for poly in lanes:
        lo, la = zip(*poly); xx, yy = proj_km(lo, la); ax.fill(xx, yy, color="#17756F", alpha=0.35, lw=0.8, ec="#0F524E", zorder=3)
    bxk, byk = proj_km(edge_lon, edge_lat); ax.plot(bxk, byk, "--", color="#0E2433", lw=1.4, zorder=5)
    for nm, lo, la in (("Pt. Conception", -120.472, 34.449), ("Santa Barbara", -119.698, 34.420), ("Ventura", -119.295, 34.275)):
        xx, yy = proj_km(lo, la); ax.plot(xx, yy, "o", ms=4, color="#0E2433", zorder=6)
        if lbl: ax.text(xx+2, yy+2, nm, fontsize=8, color="#0E2433", zorder=6)
    for la in (33.8, 34.0, 34.2, 34.4, 34.6):
        xx, yy = proj_km(np.linspace(-120.9, -118.8, 50), np.full(50, la)); ax.plot(xx, yy, color="#999", lw=0.4, zorder=1)
        ax.text(xx[0]+1, yy[0]+0.6, f"{la:.1f}°N", fontsize=7, color="#555")
    for lo in (-120.5, -120.0, -119.5, -119.0):
        xx, yy = proj_km(np.full(50, lo), np.linspace(33.6, 34.8, 50)); ax.plot(xx, yy, color="#999", lw=0.4, zorder=1)
        ax.text(np.interp(33.85, np.linspace(33.6,34.8,50), xx)+0.5, np.interp(33.85, np.linspace(33.6,34.8,50), yy), f"{abs(lo):.1f}°W", fontsize=7, color="#555")
    ax.set_xlim(0, (x1-x0)/1000); ax.set_ylim(0, (y1-y0)/1000); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#999")

fig, ax = plt.subplots(figsize=(9, 5.4), dpi=200); decorate(ax)
for (w, s), g in inb.groupby(["whale", "seg"]): 
    xx, yy = proj_km(g.lon.values, g.lat.values); ax.plot(xx, yy, color="#888", lw=0.4, alpha=0.5, zorder=2)
for stt, col in (("transit", "#17756F"), ("ARS", "#E8A33D")):
    g = inb[inb.state == stt]; xx, yy = proj_km(g.lon.values, g.lat.values)
    ax.scatter(xx, yy, s=9, color=col, edgecolor="#0E2433", linewidth=0.25, zorder=4, label=f"{stt} ({len(g)} points)")
ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
ax.set_title("Blue whale behavioral states in the study box, June–November (6-h positions, 1993–2009 tags)", fontsize=9)
fig.text(0.5, 0.01, "Coastline not drawn (add a basemap in ArcGIS Pro). Shipping lanes shaded; grey lines join consecutive 6-h positions.", ha="center", fontsize=7, color="#555")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{OUT}/fig1_behavior_map.png", bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(17, 4.8), dpi=200)
for ax, nm, ttl in ((axs[0], "all", "All positions"), (axs[1], "ars", "ARS positions (mixture model)"), (axs[2], "ars_rule", "ARS positions (speed<2 km/h, turn>90°)")):
    decorate(ax, lbl=(nm == "all")); S = surf[nm]
    im = ax.pcolormesh((np.append(gx-CELL/2, gx[-1]+CELL/2)-x0)/1000, (np.append(gy-CELL/2, gy[-1]+CELL/2)-y0)/1000,
                       np.ma.masked_invalid(S/np.nanmax(S)), cmap="YlGnBu", vmin=0, vmax=1, zorder=2, alpha=0.9)
    for poly in lanes:
        lo, la = zip(*poly); xx, yy = proj_km(lo, la); ax.fill(xx, yy, color="none", ec="#0F524E", lw=1, zorder=4)
    ax.set_title(ttl, fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.8, label="Relative use (peak = 1); 2 km cells, 10 km kernel")
fig.savefig(f"{OUT}/fig2_whale_use_surfaces.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4.6), dpi=200)
r = steps[steps.state != "NA"]
for stt, col in (("transit", "#17756F"), ("ARS", "#E8A33D")):
    q = r[r.state == stt]; ax.scatter(q.speed, q.turn, s=3, color=col, alpha=0.4, label=f"{stt} (n={len(q)})")
ax.set_xlabel("Step speed (km/h)"); ax.set_ylabel("Mean |turning angle| at step ends (degrees)"); ax.set_xlim(0, 12); ax.legend(markerscale=4)
ax.set_title("Two-state classification of observed whale steps (>= 6 h apart)", fontsize=9); fig.tight_layout()
fig.savefig(f"{OUT}/fig3_state_classification.png"); plt.close(fig)

json.dump(stats, open(f"{OUT}/whale_stats.json", "w"), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
