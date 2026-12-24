# Where Blue Whales and Ships Meet: Overlap Risk in the Santa Barbara Channel

GEOG 186/286 final project, UC Santa Barbara (Fall 2026), Nicholas Rubio.

**Question:** where in the Santa Barbara Channel do blue whales and ships overlap most, and are ships slowing down in those places?

I combined satellite-tag tracks of Eastern North Pacific blue whales (Movebank) with ship positions from AIS (NOAA/BOEM MarineCadastre, July to October 2023), then built a 2 km overlap-risk map and a speed profile for ships.

![Overlap risk map](maps/overlap_risk_map_arcgis.png)

## Main findings

- **Where:** overlap risk is concentrated in the western part of the shipping lanes. The traffic lanes cover 7.8% of the study box but hold about 67% of the overlap risk for all vessels (84% for cargo and tankers). The top 10% of grid cells hold 83% (all vessels) and 99% (cargo and tankers) of total risk.
- **Why:** ship traffic is nearly constant along the lanes, so risk follows whale density, which peaks near 34.1 N, 120.5 W.
- **Speeds:** cargo and tanker ships travelled 71.8% of their distance at 10 knots or less (median 9.6 knots), almost identical inside (71.7%) and outside (72.4%) the lanes. Passenger vessels were much faster (25.8% at or below 10 knots).
- **Sensitivity:** results are stable to the whale kernel width (rank correlation 0.98 or higher) and less stable to grid size (rank correlation 0.92 to 0.94, top-10% overlap 0.50 to 0.63).

These results are an **exposure index, not a strike probability**.

![Whale use](maps/whale_use_map_arcgis.png)

## Data

| Dataset | Source | Used |
| --- | --- | --- |
| Blue whale Argos tracks | Movebank, Mate et al., DOI 10.5441/001/1.5ph88fk2 | 16,249 fixes from 143 whales; 9,259 fixes from 129 whales after cleaning |
| Ship positions (AIS) | NOAA/BOEM MarineCadastre AccessAIS, Jul to Oct 2023 | 475,036 positions, 945 vessels, 6,926 trips |
| Shipping lanes | 33 CFR 167.451 (Santa Barbara Channel Traffic Separation Scheme) | Lane polygon, built into `scripts/ais_risk.py` |

The input data is not included in this repository. See [`data/README.md`](data/README.md) for how to get it.

## Methods (all in Python)

1. **Clean and regularize** whale tracks: remove deployment rows, flagged outliers, Argos classes B and Z, and impossible speeds; interpolate to 6-hour steps.
2. **Behavior classification:** a two-state Gaussian mixture model on speed and turning angle separates slow, winding movement (area-restricted search, usually feeding) from fast, direct travel.
3. **Kernel density estimation** (10 km Gaussian kernel, 2 km grid, NAD83 California Albers, EPSG:3310) of whale use.
4. **Ship transit counting:** AIS positions are split into trips (gap over 2 hours), short segments are interpolated, and each trip is counted once per grid cell.
5. **Map algebra overlap:** risk = normalized whale use x normalized ship transits; top-10% cells grouped into hotspots.
6. **Speed profile:** distance-weighted share of travel at 10 knots or less, inside the lanes, outside them and across the whole box.
7. **Sensitivity checks:** 5 km and 20 km kernels, 1 km and 5 km grids, vessel classes (Spearman rank correlation and top-10% Jaccard overlap).

![Behavior classification](figures/fig1_behavior_map.png)

## Repository layout

```
scripts/     shrink_ais.py, whale_pipeline.py, ais_risk.py
figures/     figures produced by the scripts (matplotlib)
maps/        final maps made in ArcGIS Pro
outputs/     summary statistics (JSON), risk table (CSV), and 2 km grids (.asc + .prj, EPSG:3310)
data/        where to put the input data (see data/README.md)
paper/       final paper (PDF)
```

## Reproduce

Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt

# 1. Reduce the raw AccessAIS download (about 900 MB) to monthly files
python3 scripts/shrink_ais.py <AccessAIS_csv> data/

# 2. Clean the whale tracks, classify behavior, build whale-use grids and figures 1-3
python3 scripts/whale_pipeline.py data/Blue_whales_Eastern_North_Pacific_1993-2008_Argos_Data.csv out_whale

# 3. Count ship transits, compute overlap risk, speed profile, sensitivity checks, figures 4-6
python3 scripts/ais_risk.py out_ais out_whale/regular_steps_with_state.csv \
    data/ais_2023_07.csv.gz data/ais_2023_08.csv.gz data/ais_2023_09.csv.gz data/ais_2023_10.csv.gz
```

Each script creates its output folder. The `.asc` grids can be opened directly in ArcGIS Pro or QGIS; the pre-computed grids are collected in `outputs/grids/`.

## Limitations

- Whale tags (1993 to 2009) and ship traffic (2023) come from different years, so the whale data show where whales typically are.
- Argos positions have errors of hundreds of meters to kilometers, and the median gap between fixes is about 9 to 16 hours.
- AIS speed is speed over ground, not through the water. The AIS data have no vessel length, so ships of 300 gross tons or more cannot be isolated. Vessels moving under 0.5 knots and pleasure craft are excluded.
- The official speed-request boundary is published only as map images, so the shipping lanes and the whole box serve as two bounding cases.
- The whale-use surface is not clipped to the ocean, so faint shading over land is a smoothing artifact.

## References

- Mate, B., et al. Blue whales, Eastern North Pacific, 1993-2008, Argos data. Movebank Data Repository. DOI 10.5441/001/1.5ph88fk2
- NOAA Office for Coastal Management and BOEM. MarineCadastre.gov AccessAIS vessel traffic data, 2023.
- 33 CFR 167.451, Santa Barbara Channel Traffic Separation Scheme.
- NOAA Channel Islands National Marine Sanctuary and Greater Farallones National Marine Sanctuary, voluntary vessel speed reduction program pages.
- Whale Safe, Benioff Ocean Science Laboratory, UC Santa Barbara (whalesafe.com).
