# GNSS radio occultation: spherical-symmetry errors

Code for a three-part study of GNSS radio occultation (RO) retrievals. The question:
when does the spherical-symmetry assumption in the standard Abel inversion cause errors,
and can they be corrected?

- part1 - Abel inversion of COSMIC-2 bending angles to refractivity, checked against
  the CDAAC retrieval and synthetic profiles.
- part2 - error analysis: COSMIC-2 compared with ERA5, and a 2D ray tracer through
  ERA5-based atmospheres to isolate the effect of horizontal gradients.
- part3 - corrections: physics-based baselines, then machine-learning models trained
  on the ray-traced cases.

Parts 2 and 3 reuse the inversion from part1 (`part1.src.abel_inversion`,
`part1.src.forward_model`) instead of copying it.

## Setup
Python 3.12.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt

## Running
Each part runs from its own folder, since paths are relative to it:

    cd part1
    ../.venv/bin/python -m pytest -q
    ../.venv/bin/python -I src/<script>.py

No data is included. COSMIC-2 profiles are downloaded with `part1/src/download_data.py`.
ERA5 fields are downloaded with `part2/src/era5_download.py` and `part2/src/download_model_levels.py`.
Those two need a Copernicus CDS account and a configured `cdsapi`.
Scripts write to `data/`, `results/` and `figures/` inside each part.
