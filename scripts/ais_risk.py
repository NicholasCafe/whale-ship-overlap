"""Ship-traffic surface, whale x ship overlap risk, and ship-speed profile.
Usage: python3 -I ais_risk.py <outdir> <whale regular_steps_with_state.csv> <ais_2023_MM.csv.gz ...>
Needs pandas, numpy, scipy, matplotlib."""
import sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from scipy import ndimage
from matplotlib.path import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

OUT, WH, FILES = sys.argv[1], sys.argv[2], sys.argv[3:]
import os; os.makedirs(OUT, exist_ok=True)
BOX = dict(lat0=33.8, lat1=34.6, lon0=-120.7, lon1=-119.0)
CELL, BW = 2000.0, 10000.0
TRIP_BREAK_S, INTERP_MAX_S = 7200, 1800
stats = {}
R = 6371.0088
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2*R*np.arcsin(np.sqrt(a))
# NAD83 / California Albers (EPSG:3310)
A_, F_ = 6378137.0, 1/298.257222101; E2 = F_*(2-F_); E = np.sqrt(E2)
def _m(p): s = np.sin(p); return np.cos(p)/np.sqrt(1-E2*s*s)
def _q(p):
    s = np.sin(p); return (1-E2)*(s/(1-E2*s*s) - (1/(2*E))*np.log((1-E*s)/(1+E*s)))
_p1, _p2 = np.radians(34.0), np.radians(40.5)
_n = (_m(_p1)**2-_m(_p2)**2)/(_q(_p2)-_q(_p1)); _C = _m(_p1)**2+_n*_q(_p1); _rho0 = A_*np.sqrt(_C-_n*_q(0.0))/_n
def albers(lon, lat):
    p = np.radians(lat); th = _n*np.radians(lon+120.0); rho = A_*np.sqrt(_C-_n*_q(p))/_n
    return rho*np.sin(th), _rho0-rho*np.cos(th)-4000000.0

# ---------- study-box geometry, grids ----------
el = np.r_[np.linspace(BOX["lon0"], BOX["lon1"], 200), np.full(100, BOX["lon1"]), np.linspace(BOX["lon1"], BOX["lon0"], 200), np.full(100, BOX["lon0"])]
ea = np.r_[np.full(200, BOX["lat0"]), np.linspace(BOX["lat0"], BOX["lat1"], 100), np.full(200, BOX["lat1"]), np.linspace(BOX["lat1"], BOX["lat0"], 100)]
bx, by = albers(el, ea); boxpath = Path(np.c_[bx, by])
LL = np.array([(la, lo) for la in np.arange(33.6, 34.8, 0.004) for lo in np.arange(-120.9, -118.8, 0.004)])
_px, _py = albers(LL[:, 1], LL[:, 0]); _tree = cKDTree(np.c_[_px, _py])
def make_grid(cell):
    x0, x1 = np.floor(bx.min()/cell)*cell, np.ceil(bx.max()/cell)*cell
    y0, y1 = np.floor(by.min()/cell)*cell, np.ceil(by.max()/cell)*cell
    gx = np.arange(x0+cell/2, x1, cell); gy = np.arange(y0+cell/2, y1, cell)
    GX, GY = np.meshgrid(gx, gy)
    inside = boxpath.contains_points(np.c_[GX.ravel(), GY.ravel()]).reshape(GX.shape)
    return dict(cell=cell, x0=x0, x1=x1, y0=y0, y1=y1, gx=gx, gy=gy, GX=GX, GY=GY, inside=inside, nx=len(gx), ny=len(gy))
def latlon(grid):
    _, ii = _tree.query(np.c_[grid["GX"].ravel(), grid["GY"].ravel()])
    return LL[ii, 0].reshape(grid["GX"].shape), LL[ii, 1].reshape(grid["GX"].shape)
def kde(grid, px, py, bw=BW):
    out = np.zeros(grid["GX"].size); cx, cy = grid["GX"].ravel(), grid["GY"].ravel()
    for k in range(0, len(cx), 800):
        dx = cx[k:k+800, None]-px[None, :]; dy = cy[k:k+800, None]-py[None, :]
        out[k:k+800] = np.exp(-(dx*dx+dy*dy)/(2*bw*bw)).sum(1)
    out = out.reshape(grid["GX"].shape); out[~grid["inside"]] = np.nan
    return out/np.nansum(out)
def sample(S, grid_from, grid_to):   # value of S (on grid_from) at the cell centres of grid_to
    ix = np.floor((grid_to["GX"]-grid_from["x0"])/grid_from["cell"]).astype(int); iy = np.floor((grid_to["GY"]-grid_from["y0"])/grid_from["cell"]).astype(int)
    ok = (ix >= 0) & (ix < grid_from["nx"]) & (iy >= 0) & (iy < grid_from["ny"])
    v = np.full(grid_to["GX"].shape, np.nan); v[ok] = S[iy[ok], ix[ok]]; return v

# Santa Barbara Channel TSS (33 CFR 167.451)
def pt(a, b, c, e): return (-(c+e/60.0), a+b/60.0)
sep = [pt(34,20.90,120,30.16), pt(34,4.00,119,15.96), pt(33,44.90,118,35.75), pt(33,43.20,118,36.95), pt(34,2.20,119,17.46), pt(34,18.90,120,30.96)]
nw_o = [pt(34,21.80,120,29.96), pt(34,4.80,119,15.16), pt(33,45.80,118,35.15)]
se_o = [pt(33,42.30,118,37.55), pt(34,1.40,119,18.26), pt(34,18.00,120,31.16)]
lanes = [nw_o+[sep[2], sep[1], sep[0]], se_o+[sep[5], sep[4], sep[3]]]
def proj_path(poly): xs, ys = albers(np.array([p[0] for p in poly]), np.array([p[1] for p in poly])); return Path(np.c_[xs, ys])
tss_path = proj_path(nw_o+se_o)

# ---------- AIS: load + clean ----------
d = pd.concat([pd.read_csv(f) for f in FILES], ignore_index=True)
d["time"] = pd.to_datetime(d["time"]); stats["ais_rows_loaded"] = len(d)
d = d.dropna(subset=["mmsi", "lat", "lon", "time"]); d = d[d.sog.fillna(0) <= 40]
d = d[d.lat.between(BOX["lat0"]-0.05, BOX["lat1"]) & d.lon.between(BOX["lon0"]-0.15, BOX["lon1"]+0.05)]
d = d.sort_values(["mmsi", "time"]).drop_duplicates(["mmsi", "time"]).reset_index(drop=True)
d["t"] = d.time.values.astype("datetime64[s]").astype(np.int64)
n_jump = 0
for _ in range(5):
    m = d.mmsi.values; same = m[1:] == m[:-1]; dt = (d.t.values[1:]-d.t.values[:-1])/3600.0
    dist = hav(d.lat.values[:-1], d.lon.values[:-1], d.lat.values[1:], d.lon.values[1:])
    bad = np.where(same & (dt > 0) & (dist > 1.0) & (dist/np.maximum(dt, 1e-6) > 92.6))[0]+1   # > 50 kn
    if len(bad) == 0: break
    n_jump += len(bad); d = d.drop(index=d.index[bad]).reset_index(drop=True)
stats["ais_rows_clean"] = len(d); stats["ais_positions_removed_impossible_jumps"] = n_jump; stats["ais_vessels"] = int(d.mmsi.nunique())
v = d.vtype.fillna(0).astype(int)
d["cls"] = np.select([v.between(60, 69), v.between(70, 79), v.between(80, 89), v == 30, v.isin([31, 32, 52])], ["passenger", "cargo", "tanker", "fishing", "tug_tow"], "other")
stats["ais_vessels_by_class"] = d.groupby("cls").mmsi.nunique().to_dict(); stats["ais_positions_by_class"] = d.cls.value_counts().to_dict()
d["x"], d["y"] = albers(d.lon.values, d.lat.values)
mm, t, x, y, sog, cls = d.mmsi.values, d.t.values, d.x.values, d.y.values, d.sog.values, d.cls.values
newtrip = np.r_[True, (mm[1:] != mm[:-1]) | ((t[1:]-t[:-1]) > TRIP_BREAK_S)]; trip = np.cumsum(newtrip); stats["ais_trips"] = int(trip.max())
dts = t[1:]-t[:-1]; valid = (trip[1:] == trip[:-1]) & (dts <= INTERP_MAX_S) & (dts > 0)
si = np.where(valid)[0]
seg = dict(x0=x[si], y0=y[si], x1=x[si+1], y1=y[si+1], trip=trip[si], cls=cls[si], sog=(sog[si]+sog[si+1])/2.0,
           month=d.time.dt.month.values[si], len=np.hypot(x[si+1]-x[si], y[si+1]-y[si]))
seg["mx"], seg["my"] = (seg["x0"]+seg["x1"])/2, (seg["y0"]+seg["y1"])/2
stats["ais_segments"] = len(si)

def transits(grid, cls_set):
    cell = grid["cell"]; nc = grid["nx"]*grid["ny"]
    ssel = np.isin(seg["cls"], cls_set); s = np.where(ssel)[0]; L = seg["len"][s]
    n = np.maximum(1, np.ceil(L/(cell/2))).astype(int); rep = n+1
    idx = np.repeat(s, rep); starts = np.cumsum(rep)-rep; k = np.arange(rep.sum())-np.repeat(starts, rep); f = k/np.repeat(n, rep)
    X = seg["x0"][idx]+f*(seg["x1"][idx]-seg["x0"][idx]); Y = seg["y0"][idx]+f*(seg["y1"][idx]-seg["y0"][idx]); tr = seg["trip"][idx]
    p = np.where(np.isin(cls, cls_set))[0]; X = np.r_[X, x[p]]; Y = np.r_[Y, y[p]]; tr = np.r_[tr, trip[p]]
    ix = np.floor((X-grid["x0"])/cell).astype(int); iy = np.floor((Y-grid["y0"])/cell).astype(int)
    ok = (ix >= 0) & (ix < grid["nx"]) & (iy >= 0) & (iy < grid["ny"])
    u = np.unique(tr[ok].astype(np.int64)*nc+(iy[ok]*grid["nx"]+ix[ok]))
    cnt = np.bincount(u % nc, minlength=nc).reshape(grid["ny"], grid["nx"]).astype(float); cnt[~grid["inside"]] = np.nan
    return cnt
ALL = ["passenger", "cargo", "tanker", "fishing", "tug_tow", "other"]; LARGE = ["cargo", "tanker"]

# ---------- whale-use surface ----------
w = pd.read_csv(WH); w["t"] = pd.to_datetime(w.t)
w = w[w.lat.between(BOX["lat0"], BOX["lat1"]) & w.lon.between(BOX["lon0"], BOX["lon1"]) & w.t.dt.month.between(6, 11) & (w.state != "NA")]
wx, wy = albers(w.lon.values, w.lat.values); stats["whale_points_used"] = len(w); stats["whales_used"] = int(w.whale.nunique())

G2 = make_grid(2000.0); lat2, lon2 = latlon(G2)
Wh = kde(G2, wx, wy); S_all = transits(G2, ALL); S_large = transits(G2, LARGE)
def norm(S): return S/np.nansum(S)
def risk(Wm, Sm): r = Wm*norm(Sm); return r/np.nanmax(r)
Rk = risk(Wh, S_all); Rk_large = risk(Wh, S_large)
inside = G2["inside"]; tss_cell = tss_path.contains_points(np.c_[G2["GX"].ravel(), G2["GY"].ravel()]).reshape(inside.shape) & inside

# ---------- headline numbers ----------
stats["ship_transits"] = dict(all_max_cell=int(np.nanmax(S_all)), large_max_cell=int(np.nanmax(S_large)),
    all_total_vessel_trips=int(trip.max()), share_of_all_transit_cells_inside_TSS=round(float(np.nansum(S_all[tss_cell])/np.nansum(S_all)), 3),
    share_of_large_transit_cells_inside_TSS=round(float(np.nansum(S_large[tss_cell])/np.nansum(S_large)), 3))
stats["whale_use_inside_TSS_share"] = round(float(np.nansum(Wh[tss_cell])), 3)
stats["TSS_area_share_of_box_cells"] = round(float(tss_cell.sum()/inside.sum()), 3)
stats["risk_inside_TSS_share_all"] = round(float(np.nansum(Rk[tss_cell])/np.nansum(Rk)), 3)
stats["risk_inside_TSS_share_large"] = round(float(np.nansum(Rk_large[tss_cell])/np.nansum(Rk_large)), 3)
def hotspots(Rm, name, k=6):
    thr = np.nanpercentile(Rm[inside], 90); top = (Rm >= thr) & inside
    lab, n = ndimage.label(top, structure=np.ones((3, 3))); tot = np.nansum(Rm); comps = []
    for i in range(1, n+1):
        m = lab == i; sh = float(np.nansum(Rm[m])/tot); j = np.unravel_index(np.nanargmax(np.where(m, Rm, np.nan)), Rm.shape)
        comps.append(dict(cells=int(m.sum()), share_of_total_risk=round(sh, 3), peak_lat=round(float(lat2[j]), 3), peak_lon=round(float(lon2[j]), 3),
                          lat_range=[round(float(lat2[m].min()), 2), round(float(lat2[m].max()), 2)], lon_range=[round(float(lon2[m].min()), 2), round(float(lon2[m].max()), 2)],
                          inside_TSS_share=round(float(tss_cell[m].mean()), 2)))
    comps.sort(key=lambda c: -c["share_of_total_risk"])
    return dict(top10pct_cells=int(top.sum()), top10pct_share_of_total_risk=round(float(np.nansum(Rm[top])/tot), 3), components=comps[:k])
stats["hotspots_all_vessels"] = hotspots(Rk, "all"); stats["hotspots_cargo_tanker"] = hotspots(Rk_large, "large")
# whale use vs ship traffic: where do they agree?
m_ = inside; stats["spearman_whale_vs_ship_all"] = round(float(spearmanr(Wh[m_], S_all[m_])[0]), 3); stats["spearman_whale_vs_ship_large"] = round(float(spearmanr(Wh[m_], S_large[m_])[0]), 3)

# ---------- sensitivity ----------
sens = {}
def top_overlap(A, B):
    a = (A >= np.nanpercentile(A[inside], 90)) & inside; b = (B >= np.nanpercentile(B[inside], 90)) & inside; return round(float((a & b).sum()/(a | b).sum()), 3)
sens["large_vs_all_rank_corr"] = round(float(spearmanr(Rk[m_], Rk_large[m_])[0]), 3); sens["large_vs_all_top10_jaccard"] = top_overlap(Rk, Rk_large)
for bw in (5000.0, 20000.0):
    R2 = risk(kde(G2, wx, wy, bw), S_all); sens[f"whale_kernel_{int(bw/1000)}km_rank_corr"] = round(float(spearmanr(Rk[m_], R2[m_])[0]), 3); sens[f"whale_kernel_{int(bw/1000)}km_top10_jaccard"] = top_overlap(Rk, R2)
for cell in (1000.0, 5000.0):
    Gc = make_grid(cell); Rc = risk(kde(Gc, wx, wy), transits(Gc, ALL)); Rs = sample(Rc, Gc, G2)
    ok = m_ & np.isfinite(Rs); sens[f"grid_{int(cell/1000)}km_rank_corr"] = round(float(spearmanr(Rk[ok], Rs[ok])[0]), 3); sens[f"grid_{int(cell/1000)}km_top10_jaccard"] = top_overlap(np.where(ok, Rk, np.nan), np.where(ok, Rs, np.nan))
stats["sensitivity"] = sens

# ---------- ship speed profile (10-knot request) ----------
sg = pd.DataFrame(dict(cls=seg["cls"], month=seg["month"], sog=seg["sog"], km=seg["len"]/1000.0, in_tss=tss_path.contains_points(np.c_[seg["mx"], seg["my"]])))
sg = sg[sg.km > 0]
def speed_rows(df, label):
    rows = {}
    for zone, g in (("inside_TSS", df[df.in_tss]), ("outside_TSS", df[~df.in_tss]), ("all", df)):
        if g.km.sum() == 0: continue
        rows[zone] = dict(km=round(float(g.km.sum()), 0), share_km_at_or_below_10kn=round(float(g.km[g.sog <= 10].sum()/g.km.sum()), 3),
                          share_km_over_12kn=round(float(g.km[g.sog > 12].sum()/g.km.sum()), 3), median_sog_kn=round(float(np.median(np.repeat(g.sog.values, np.maximum(1, (g.km.values/0.5).astype(int))))), 1))
    return rows
stats["speed_cargo_tanker"] = speed_rows(sg[sg.cls.isin(LARGE)], "large"); stats["speed_passenger"] = speed_rows(sg[sg.cls == "passenger"], "passenger")
stats["speed_all_vessels"] = speed_rows(sg, "all")
stats["speed_cargo_tanker_by_month"] = {int(mo): speed_rows(g, "")["all"] for mo, g in sg[sg.cls.isin(LARGE)].groupby("month")}
stats["speed_cargo_tanker_inside_TSS_by_month"] = {int(mo): speed_rows(g, "").get("inside_TSS") for mo, g in sg[sg.cls.isin(LARGE)].groupby("month")}

# ---------- outputs: grids, table, figures ----------
PRJ = ('PROJCS["NAD_1983_California_(Teale)_Albers",GEOGCS["GCS_North_American_1983",DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],'
       'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Albers"],PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",-4000000.0],'
       'PARAMETER["Central_Meridian",-120.0],PARAMETER["Standard_Parallel_1",34.0],PARAMETER["Standard_Parallel_2",40.5],PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')
def write_asc(S, name):
    with open(f"{OUT}/{name}.asc", "w") as f:
        f.write(f"ncols {G2['nx']}\nnrows {G2['ny']}\nxllcorner {G2['x0']}\nyllcorner {G2['y0']}\ncellsize {G2['cell']}\nNODATA_value -9999\n")
        for row in np.flipud(np.nan_to_num(S, nan=-9999.0)): f.write(" ".join(f"{v_:.6g}" for v_ in row)+"\n")
    open(f"{OUT}/{name}.prj", "w").write(PRJ)
write_asc(S_all, "ship_transits_all_2km"); write_asc(S_large, "ship_transits_cargo_tanker_2km"); write_asc(Rk, "overlap_risk_all_2km"); write_asc(Rk_large, "overlap_risk_cargo_tanker_2km")
tab = pd.DataFrame(dict(lat=lat2[inside], lon=lon2[inside], whale_use=Wh[inside], ship_transits_all=S_all[inside], ship_transits_cargo_tanker=S_large[inside], risk_all=Rk[inside], risk_cargo_tanker=Rk_large[inside], in_TSS=tss_cell[inside]))
tab.sort_values("risk_all", ascending=False).to_csv(f"{OUT}/risk_cells_2km.csv", index=False)

def proj_km(lon, lat): a, b = albers(np.asarray(lon, float), np.asarray(lat, float)); return (a-G2["x0"])/1000, (b-G2["y0"])/1000
def decorate(ax, lbl=True):
    for poly in lanes:
        lo, la = zip(*poly); xx, yy = proj_km(lo, la); ax.fill(xx, yy, color="none", ec="#0E2433", lw=1.0, zorder=4)
    bxk, byk = proj_km(el, ea); ax.plot(bxk, byk, "--", color="#0E2433", lw=1.2, zorder=5)
    for nm, lo, la in (("Pt. Conception", -120.472, 34.449), ("Santa Barbara", -119.698, 34.420), ("Ventura", -119.295, 34.275)):
        xx, yy = proj_km(lo, la); ax.plot(xx, yy, "o", ms=3.5, color="#0E2433", zorder=6)
        if lbl: ax.text(xx+2, yy+2, nm, fontsize=7, color="#0E2433", zorder=6)
    ax.set_xlim(0, (G2["x1"]-G2["x0"])/1000); ax.set_ylim(0, (G2["y1"]-G2["y0"])/1000); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#999")
ex = (np.append(G2["gx"]-G2["cell"]/2, G2["gx"][-1]+G2["cell"]/2)-G2["x0"])/1000; ey = (np.append(G2["gy"]-G2["cell"]/2, G2["gy"][-1]+G2["cell"]/2)-G2["y0"])/1000

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
for ax, S, ttl in ((axs[0], S_all, "All vessels (excl. pleasure craft)"), (axs[1], S_large, "Cargo and tanker vessels")):
    decorate(ax, lbl=(ax is axs[0])); Z = np.ma.masked_where(~np.isfinite(S) | (S < 1), S)
    im = ax.pcolormesh(ex, ey, Z, cmap="magma_r", norm=LogNorm(vmin=1, vmax=np.nanmax(S_all)), zorder=2); ax.set_title(ttl, fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.85, label="Vessel transits per 2 km cell, Jul–Oct 2023 (log scale)"); fig.savefig(f"{OUT}/fig4_ship_traffic.png", bbox_inches="tight"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
for ax, Rm, ttl in ((axs[0], Rk, "Overlap risk: whale use × all-vessel traffic"), (axs[1], Rk_large, "Overlap risk: whale use × cargo/tanker traffic")):
    decorate(ax, lbl=(ax is axs[0])); im = ax.pcolormesh(ex, ey, np.ma.masked_invalid(Rm), cmap="YlOrRd", vmin=0, vmax=1, zorder=2)
    thr = np.nanpercentile(Rm[inside], 90); ax.contour((G2["gx"]-G2["x0"])/1000, (G2["gy"]-G2["y0"])/1000, np.nan_to_num(Rm, nan=0), levels=[thr], colors="#0E2433", linewidths=1.2, zorder=7); ax.set_title(ttl, fontsize=10)
fig.colorbar(im, ax=axs, shrink=0.85, label="Relative risk (peak = 1); dark line = top 10% of cells"); fig.savefig(f"{OUT}/fig5_overlap_risk.png", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4), dpi=200); bar = sg[sg.cls.isin(LARGE)]; mons = sorted(bar.month.unique()); wd = 0.38
for off, (nm, flt, col) in enumerate((("inside lanes (TSS)", bar.in_tss, "#17756F"), ("outside lanes", ~bar.in_tss, "#E8A33D"))):
    vals = [float(bar[flt & (bar.month == mo)].pipe(lambda g: g.km[g.sog <= 10].sum()/max(g.km.sum(), 1e-9))) for mo in mons]
    ax.bar(np.arange(len(mons))+(off-0.5)*wd, vals, wd, label=nm, color=col)
ax.set_xticks(range(len(mons))); ax.set_xticklabels(["Jul", "Aug", "Sep", "Oct"][:len(mons)]); ax.set_ylim(0, 1); ax.set_ylabel("Share of distance travelled at ≤ 10 knots")
ax.set_title("Cargo and tanker speeds vs the 10-knot request (2023)", fontsize=9); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig6_speed_profile.png"); plt.close(fig)
json.dump(stats, open(f"{OUT}/ais_risk_stats.json", "w"), indent=1, default=str); print(json.dumps(stats, indent=1, default=str))
