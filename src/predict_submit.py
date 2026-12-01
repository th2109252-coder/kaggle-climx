"""Predict + indices + submission for a trained ClimX lite-grid emulator.

Usage:
    HDF5_USE_FILE_LOCKING=FALSE python src/predict_submit.py --model ridge
    HDF5_USE_FILE_LOCKING=FALSE python src/predict_submit.py --model nn

Steps (official repo code throughout):
  1. Load X_test (preprocessed test forcings, ssp245).
  2. Predict the 7 daily fields (scaled anomalies) with the trained model.
  3. Reverse preprocessing: unscale -> reverse stationarize (add monthly
     climatology back) -> reverse log transform -> physical daily fields.
  4. Compute the 15 ETCCDI indices from the daily fields (official xclim
     code — indices are NEVER predicted directly).
  5. format_indices (annual resample for TXx/Rx5day/TNn), upscale 16x to the
     full 192x288 grid (official nearest-neighbour + extrapolate).
  6. Write submission_lite/submission_<model>.parquet (official writer).
  7. Verify the parquet against the sample format (rows, columns, no NaN).

Outputs:
  output/y_pred_<model>.zarr            (physical daily fields, ssp245)
  results_lite/<model>_indices.nc       (lite-grid annual indices)
  submission_lite/submission_<model>.parquet
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "official-repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import xarray as xr
from tqdm.auto import tqdm

import src.indices_xclim as I
from src.data_preprocessing.preprocessing_utils import (
    scale_variables, log_transform, stationarize,
)
from src.utils.indices_utils import format_indices
from src.utils.kaggle_submission import write_kaggle_submission_parquet
from src.utils.original_data_values import LAT, LON


def reverse_preprocessing(y_scaled, metadata):
    """Undo scale -> stationarize -> log transform. Returns physical fields."""
    cfg = metadata["scaling_params"]["scaling_params"]
    y_anom = scale_variables(y_scaled, cfg, reverse=True)
    mode = metadata.get("stationarization_mode", "monthly")
    if mode != "none":
        clim = xr.open_dataset(metadata["climatology_path"])
        y_log = stationarize(y_anom, clim, reverse=True, stationarization_mode=mode)
        for dim in ("time_month", "time_year", "month", "stat"):
            if dim in y_log.dims:
                y_log = y_log.isel({dim: 0}, drop=True)
    else:
        y_log = y_anom
    info = metadata["scaling_params"].get("_log_transform_info", {})
    y = y_log
    if info:
        for var, inf in info.items():
            if var in y:
                y = log_transform(y, [var], epsilon=inf["epsilon"], reverse=True)
    return y.astype(np.float32)


def load_hist_baseline():
    """Historical data (physical units) for WSDI/CSDI/R95p percentile
    thresholds (base period 1961-1990). Uses the 1932-2014 hist file,
    which fully covers the base period; returns an xr.Dataset."""
    hist_path = (
        ROOT / "data" / "lite"
        / "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_hist_train_1932_2014.nc"
    )
    ds = xr.open_dataset(hist_path)
    if "forcing_scenario" in ds.dims:
        ds = ds.isel(forcing_scenario=0, drop=True)
    return ds


def compute_indices(y_pred):
    """Compute the 15 ETCCDI indices from predicted daily fields."""
    if "forcing_scenario" in y_pred.dims:
        y_pred = y_pred.isel(forcing_scenario=0, drop=True)
    hist = load_hist_baseline()
    indices = {}
    for name, func in tqdm(I.SELECTED_INDICES.items(), desc="Indices"):
        params = {}
        import inspect
        sig = inspect.signature(func).parameters
        if "historical_data_path" in sig:
            params["historical_data_path"] = hist
        indices[name] = func(y_pred, **params)
    return indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ridge", "nn"], required=True)
    args = ap.parse_args()

    prep = ROOT / "preprocessing_data_lite"
    with open(prep / "scaling_parameters_lite.json") as f:
        scaling = json.load(f)
    metadata = {
        "climatology_path": str(prep / "climatology_lite.nc"),
        "scaling_params_path": str(prep / "scaling_parameters_lite.json"),
        "scaling_params": scaling,
        "stationarization_mode": "monthly",
    }

    X_test = xr.open_dataset(prep / "X_test.nc")
    print("X_test:", dict(X_test.sizes), flush=True)

    models_dir = ROOT / "models_lite"
    out_dir = ROOT / "output"
    out_dir.mkdir(exist_ok=True)

    # --- Predict (scaled anomalies) ---
    if args.model == "ridge":
        from ridge_baseline import RidgeEmulator
        m = RidgeEmulator.load(models_dir / "ridge.npz")
        y_pred_scaled = m.predict(X_test)
    else:
        import torch
        from src.models.nn_model import NNBaseline
        torch.manual_seed(42)
        n_lat = int(X_test.sizes["lat"])
        n_lon = int(X_test.sizes["lon"])
        model_params = {
            "n_lat": n_lat,
            "n_lon": n_lon,
            "n_forcing_vars": len(X_test.data_vars),
            "n_target_vars": 7,
            "learning_rate": 1e-3,
            "separate_output_heads": True,
        }
        em = NNBaseline(model_params)
        em.load(models_dir / "nn" / "last.ckpt")
        y_pred_scaled = em.predict(
            X_test, target_vars=["huss", "pr", "psl", "sfcWind", "tas", "tasmax", "tasmin"],
            out_path=str(out_dir / f"y_pred_{args.model}_scaled.zarr"),
        )

    # --- Reverse preprocessing to physical daily fields ---
    print("Reversing preprocessing ...", flush=True)
    y_pred = reverse_preprocessing(y_pred_scaled, metadata)
    y_pred = y_pred.chunk({"time": 365})
    y_pred.to_zarr(out_dir / f"y_pred_{args.model}.zarr", mode="w")
    print("Physical daily fields saved.", flush=True)

    # --- Indices from daily fields ---
    print("Computing indices ...", flush=True)
    indices_pred = compute_indices(y_pred)
    indices_pred = format_indices(indices_pred, args.model, "lite", save_indices=True)
    indices_ds = xr.Dataset(indices_pred)
    print("Lite indices:", dict(indices_ds.sizes), sorted(indices_ds.data_vars), flush=True)

    # --- Upscale indices 16x to the full grid (official method) ---
    lat = np.asarray(LAT, dtype=float)
    lon = np.asarray(LON, dtype=float)
    indices_ds = indices_ds.sortby("lat").sortby("lon")
    indices_full = indices_ds.interp(lat=lat, lon=lon, method="nearest",
                                     kwargs={"fill_value": "extrapolate"})
    print("Full indices:", dict(indices_full.sizes), flush=True)

    # --- Write submission parquet ---
    sub_dir = ROOT / "submission_lite"
    sub_dir.mkdir(exist_ok=True)
    sub_path = sub_dir / f"submission_{args.model}.parquet"
    write_kaggle_submission_parquet(indices_full, sub_path)
    print(f"Submission written: {sub_path}", flush=True)

    # --- Verify against the sample format ---
    import pandas as pd
    df = pd.read_parquet(sub_path)
    sample = pd.read_parquet(ROOT / "data" / "sample_submission.parquet")
    assert list(df.columns) == list(sample.columns), f"columns differ: {list(df.columns)}"
    assert len(df) == len(sample) == 4755456, f"rows: {len(df)}"
    assert int(df["row_id"].min()) == 0 and int(df["row_id"].max()) == 4755455
    assert not df.isna().any().any(), "NaNs present"
    print("VERIFIED: 4,755,456 rows x 16 cols, row_id 0..4755455, no NaN.", flush=True)
    print(df.describe().T[["mean", "min", "max"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
