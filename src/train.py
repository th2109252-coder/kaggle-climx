"""Train a ClimX lite-grid emulator: ridge (fast) or the official NN.

Usage:
    HDF5_USE_FILE_LOCKING=FALSE python src/train.py --model ridge
    HDF5_USE_FILE_LOCKING=FALSE python src/train.py --model nn --epochs 5

Requires preprocessing_data_lite/ (see src/run_preprocess.py).
Outputs:
    models_lite/ridge.npz            (ridge coefficients)
    models_lite/nn/                  (official NNBaseline checkpoint dir)
"""
import os
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "official-repo"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src"))

import xarray as xr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ridge", "nn"], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    prep = ROOT / "preprocessing_data_lite"
    X_train = xr.open_dataset(prep / "X_train.nc")
    y_train = xr.open_dataset(prep / "y_train.nc")
    print("X_train:", dict(X_train.sizes), sorted(X_train.data_vars), flush=True)
    print("y_train:", dict(y_train.sizes), sorted(y_train.data_vars), flush=True)

    models_dir = ROOT / "models_lite"
    models_dir.mkdir(exist_ok=True)

    if args.model == "ridge":
        from ridge_baseline import RidgeEmulator
        m = RidgeEmulator(alpha=args.alpha)
        m.fit(X_train, y_train)
        out = models_dir / "ridge.npz"
        m.save(out)
        print(f"Ridge saved to {out}", flush=True)
    else:
        import torch
        from src.models.nn_model import NNBaseline
        torch.manual_seed(42)
        n_lat = int(X_train.sizes["lat"])
        n_lon = int(X_train.sizes["lon"])
        model_params = {
            "n_lat": n_lat,
            "n_lon": n_lon,
            "n_forcing_vars": len(X_train.data_vars),
            "n_target_vars": len(y_train.data_vars),
            "learning_rate": args.lr,
            "separate_output_heads": True,
        }
        model_path = models_dir / "nn"
        emulator = NNBaseline(model_params)
        trainer_params = {"max_epochs": args.epochs, "model_path": model_path}
        emulator.fit(X_train, y_train, trainer_params=trainer_params)
        # NOTE: do NOT call emulator.save(model_path) — Lightning's
        # save_checkpoint needs a file path, not the directory. The
        # ModelCheckpoint callback already wrote best-model-*.ckpt and
        # last.ckpt into models_lite/nn/; predict_submit.py loads last.ckpt.
        print(f"NN checkpoints in {model_path}", flush=True)
        if hasattr(emulator, "plot_loss"):
            emulator.plot_loss()


if __name__ == "__main__":
    main()
