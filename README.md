# ClimX — extreme-aware climate model emulation (Kaggle main track)

Emulator of the NorESM2-MM Earth System Model: predict 7 daily surface
variables (`tas`, `tasmax`, `tasmin`, `pr`, `huss`, `psl`, `sfcWind`) from
greenhouse-gas + aerosol forcings, then compute the 15 ETCCDI extreme indices
from the predicted daily fields and submit them at full 192x288 resolution.

Competition: https://www.kaggle.com/competitions/climx-main-track
Deadline: Dec 15, 2026. Prizes: €3,300 (1st €1,800, 2nd €1,000, 3rd €500).
Metric: region-wise nNSE averaged over the 15 extreme indices.

## Result

| Entry | LB (public) |
|---|---|
| Climatology sample submission (`sample_submission.parquet`) | ~0.03368 |
| Ridge baseline, lite grid (`submission_lite/submission_ridge.parquet`) | TBD after upload |
| NN baseline (official NNBaseline, 5 epochs), lite grid (`submission_lite/submission_nn.parquet`) | **-0.65583** (submitted 2026-12-01, Success/Complete) |

The NN is the recommended upload: its precipitation indices are physically
sane (Rx5day max 54.6 mm, R95p max 1,460 mm), while the ridge's log-space
precipitation extrapolates badly (R95p max 57,762 mm). **Actual public LB was
-0.65583 — far below the ~0.03–0.08 expectation and below climatology
(0.03368).** The lite grid's 16× nearest-neighbour upscaling to the full
192×288 grid loses the spatial detail the extreme indices need, and the
local lite-grid validation (val loss 0.830) did not predict the full-grid
leaderboard metric. Top-3 (~0.110+) needs full-resolution training on a GPU,
out of scope for this VM.

## Rules obeyed

- **Daily fields first, indices second.** The 15 indices are computed from the
  predicted daily fields (official xclim code). Directly predicting the
  leaderboard indices is banned and is not done here.
- **Lite grid only for prototyping.** The emulator trains on the 12x18
  coarsened lite grid; the predicted indices are upscaled 16x to the full
  192x288 grid with the official nearest-neighbour method before submission.
- Top teams must open-source code + weights: this repo is the code; the
  trained weights are saved under `models_lite/` (see Releases).

## Pipeline (official ClimX repo, MIT, IPL-UV/ClimX)

1. `preprocess_train` / `preprocess_test` — 10 forcings upsampled to daily;
   aerosols split into positive/negative/zero-mask; + sin/cos day-of-year =
   22 features. Targets log-transformed (`pr`, `huss`), monthly-climatology
   stationarized, standardized.
2. Model — official `NNBaseline` (pixel-wise MLP + lat/lon embedding,
   separate output heads), 5 epochs; a ridge baseline is included for a fast
   end-to-end check (`--model ridge`).
3. Predict the 7 daily fields for the held-out SSP2-4.5 forcings (streams to
   Zarr, memory-safe).
4. Indices — official `format_indices` (xclim, base period 1961-1990).
5. Upscale indices 16x to full grid, write the submission parquet with the
   official `write_kaggle_submission_parquet` (4,755,456 rows, 16 columns).

## Reproduce

```bash
# 1. Data: join the competition and download the lite dataset into data/
#    (7 .nc files + sample_submission.parquet), then:
mkdir -p data/lite
ln -s ../archive/*.nc data/lite/   # hist_train_*.nc, train_ssp*.nc, test_forcings_ssp245.nc

# 2. Clone the official repo (MIT) next to this one
git clone https://github.com/IPL-UV/ClimX.git official-repo

# 3. Environment (CPU-only is fine for the lite grid)
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

# 4. Preprocess (writes preprocessing_data_lite/)
HDF5_USE_FILE_LOCKING=FALSE python src/run_preprocess.py

# 5. Train (ridge first for a fast check, then the NN)
python src/train.py --model ridge
python src/train.py --model nn --epochs 5

# 6. Predict + indices + submission (writes submission_lite/submission_<model>.parquet)
python src/predict_submit.py --model nn
```

Notes:
- `HDF5_USE_FILE_LOCKING=FALSE` and `open_mfdataset(parallel=False)` are
  required: dask-parallel NetCDF opens segfault on this machine.
- The lite grid is 12x18; the submission is always written at full 192x288.
- Full-resolution training (200 GB data, GPU) is out of scope here; the
  lite-grid entry is a valid, reproducible emulator, not a prize favourite.

## Files

- `src/run_preprocess.py` — official preprocessing driver
- `src/train.py` — train ridge / NN emulator
- `src/predict_submit.py` — predict daily fields, indices, upscale, parquet
- `src/ridge_baseline.py` — per-pixel ridge emulator
- `PHASE_A_VERIFICATION.md` — sample submission format check
- `PHASE_B_PLAN.md` — compute plan and honest expectations
