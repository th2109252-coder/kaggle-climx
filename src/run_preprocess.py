"""Run the official ClimX preprocessing on the lite Kaggle data.

Uses the official repo's preprocess_train / preprocess_test (src/data_preprocessing).
Writes:
  preprocessing_data_lite/X_train.nc, y_train.nc, X_test.nc,
  preprocessing_data_lite/climatology_lite.nc,
  preprocessing_data_lite/scaling_parameters_lite.json
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent / "official-repo"
sys.path.insert(0, str(REPO))

import numpy as np
from src.utils.hugging_face_utils import open_climx_virtual_datasets
from src.data_preprocessing.preprocessing import preprocess_train, preprocess_test

DATA_VERSION = "lite"
DATA_PATH = Path(__file__).resolve().parent.parent / "data"
PREP_PATH = Path(__file__).resolve().parent.parent / f"preprocessing_data_{DATA_VERSION}"
PREP_PATH.mkdir(parents=True, exist_ok=True)

print("Opening virtual datasets ...", flush=True)
dataset = open_climx_virtual_datasets(DATA_PATH, DATA_VERSION, parallel=False)
print("hist:", dict(dataset.hist.sizes), flush=True)
print("train:", dict(dataset.train.sizes), flush=True)
print("test:", dict(dataset.test_forcings.sizes), flush=True)

print("Preprocessing train ...", flush=True)
X_train, y_train, metadata = preprocess_train(
    dataset,
    preprocessing_path=PREP_PATH,
    version=DATA_VERSION,
    scaling_params_path=None,
    load_into_memory=False,
)
print("X_train:", dict(X_train.sizes), sorted(X_train.data_vars), flush=True)
print("y_train:", dict(y_train.sizes), sorted(y_train.data_vars), flush=True)

print("Saving X_train / y_train ...", flush=True)
X_train = X_train.chunk({"time": 30, "lat": -1, "lon": -1})
X_train.to_netcdf(PREP_PATH / "X_train.nc")
y_train = y_train.chunk({"time": 30, "lat": -1, "lon": -1})
y_train.to_netcdf(PREP_PATH / "y_train.nc")
print("Saved train.", flush=True)

print("Preprocessing test ...", flush=True)
X_test, metadata_test = preprocess_test(
    dataset,
    preprocessing_path=PREP_PATH,
    version=DATA_VERSION,
    scaling_params_path=PREP_PATH / f"scaling_parameters_{DATA_VERSION}.json",
    load_into_memory=False,
)
print("X_test:", dict(X_test.sizes), sorted(X_test.data_vars), flush=True)
X_test = X_test.astype(np.float32).chunk({"time": 30, "lat": -1, "lon": -1})
encoding = {var: {"zlib": False, "_FillValue": None} for var in X_test.data_vars}
X_test.to_netcdf(PREP_PATH / "X_test.nc", encoding=encoding)
print("Saved test.", flush=True)
print("DONE", flush=True)
