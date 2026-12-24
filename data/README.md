# Data

The input data is not stored in this repository. Download it from the original sources:

## Blue whale tracks (Argos satellite tags)
- Dataset: "Blue whales, Eastern North Pacific, 1993-2008, Argos data", Movebank Data Repository.
- Citation / DOI: Mate, B., et al. DOI 10.5441/001/1.5ph88fk2
- Check the dataset's license and terms on Movebank before redistributing it.
- Save the CSV in this folder as `Blue_whales_Eastern_North_Pacific_1993-2008_Argos_Data.csv`.

## Ship positions (AIS), July to October 2023
- Source: NOAA / BOEM MarineCadastre.gov, AccessAIS (https://marinecadastre.gov/accessais/).
- Area ordered: about 120.83 W to 119.0 W, up to about 33.8 N to 34.5 N (Santa Barbara Channel and its western approach), July 1 to October 31, 2023.
- The raw download is large (about 900 MB for the four months). `scripts/shrink_ais.py` reduces it to monthly `ais_2023_MM.csv.gz` files (one position per vessel per 5 minutes, speed over ground of at least 0.5 knots, pleasure craft and type 36/37 excluded).

## Shipping lanes
- The Santa Barbara Channel Traffic Separation Scheme polygon is built into `scripts/ais_risk.py` from the coordinates in 33 CFR 167.451.
