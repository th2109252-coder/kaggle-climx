"""Per-pixel ridge emulator for ClimX lite grid.

Fits one ridge regression per grid cell and target variable, mapping the 22
preprocessed (stationarized, standardized) forcing features to the 7
stationarized, standardized daily targets. Uses chunked normal equations so
it never loads the full training set into memory.

This is the fast pipeline validator: it produces a real, valid emulator
submission while the NN trains. It is NOT expected to beat the NN on
temperature extremes, but it exercises predict -> reverse-preprocess ->
indices -> upscale -> parquet end to end.
"""
import numpy as np
import xarray as xr


class RidgeEmulator:
    def __init__(self, alpha=1.0):
        self.alpha = float(alpha)
        self.coef_ = None          # (n_lat, n_lon, n_features, n_targets)
        self.intercept_ = None     # (n_lat, n_lon, n_targets)
        self.feature_vars = None
        self.target_vars = None

    def fit(self, X, y, time_chunk=2000):
        """X, y: xarray Datasets with dims (time/sample, lat, lon), optionally
        with a forcing_scenario dim (stacked into 'sample' first).
        Accumulates per-pixel normal equations in time chunks."""
        if "forcing_scenario" in X.dims:
            X = X.stack(sample=("forcing_scenario", "time"))
            y = y.stack(sample=("forcing_scenario", "time"))
        self.feature_vars = list(X.data_vars)
        self.target_vars = list(y.data_vars)
        n_lat = int(X.sizes["lat"])
        n_lon = int(X.sizes["lon"])
        n_feat = len(self.feature_vars)
        n_targ = len(self.target_vars)
        time_dim = "time" if "time" in X.dims else "sample"
        n_time = int(X.sizes[time_dim])

        # Accumulators: (lat, lon, feat, feat) and (lat, lon, feat, targ)
        XtX = np.zeros((n_lat, n_lon, n_feat, n_feat), dtype=np.float64)
        XtY = np.zeros((n_lat, n_lon, n_feat, n_targ), dtype=np.float64)
        Xt1 = np.zeros((n_lat, n_lon, n_feat), dtype=np.float64)   # sum of X
        Ysum = np.zeros((n_lat, n_lon, n_targ), dtype=np.float64)  # sum of y
        n = 0

        for t0 in range(0, n_time, time_chunk):
            t1 = min(n_time, t0 + time_chunk)
            xb = (
                X.isel({time_dim: slice(t0, t1)})
                .to_array(dim="feature")
                .transpose("feature", time_dim, "lat", "lon")
                .values.astype(np.float64, copy=False)
            )  # (feat, T, lat, lon)
            yb = (
                y.isel({time_dim: slice(t0, t1)})
                .to_array(dim="target")
                .transpose("target", time_dim, "lat", "lon")
                .values.astype(np.float64, copy=False)
            )  # (targ, T, lat, lon)
            # -> (pixels, T, feat) and (pixels, T, targ); batched GEMM
            P = n_lat * n_lon
            xb = np.transpose(xb, (2, 3, 1, 0)).reshape(P, t1 - t0, n_feat)
            yb = np.transpose(yb, (2, 3, 1, 0)).reshape(P, t1 - t0, n_targ)
            XtX += np.matmul(xb.transpose(0, 2, 1), xb).reshape(n_lat, n_lon, n_feat, n_feat)
            XtY += np.matmul(xb.transpose(0, 2, 1), yb).reshape(n_lat, n_lon, n_feat, n_targ)
            Xt1 += xb.sum(axis=1).reshape(n_lat, n_lon, n_feat)
            Ysum += yb.sum(axis=1).reshape(n_lat, n_lon, n_targ)
            n += t1 - t0

        # Ridge with intercept: centre X and y per pixel, then solve.
        x_mean = Xt1 / n                       # (lat, lon, feat)
        y_mean = Ysum / n                      # (lat, lon, targ)
        # Covariance form: XtX - n * outer(x_mean, x_mean)
        A = XtX - n * np.einsum("lij,lik->lijk", x_mean, x_mean)
        b = XtY - n * np.einsum("lij,lik->lijk", x_mean, y_mean)
        A = A + self.alpha * np.eye(n_feat)[None, None, :, :]
        # Solve A @ coef = b for each pixel: (lat, lon, feat, targ)
        self.coef_ = np.linalg.solve(A, b)
        self.intercept_ = y_mean - np.einsum("lijk,lij->lik", self.coef_, x_mean)
        return self

    def predict(self, X, time_chunk=2000):
        """Return an xarray Dataset of predictions with dims (time, lat, lon)."""
        if self.coef_ is None:
            raise RuntimeError("fit() first")
        if "forcing_scenario" in X.dims:
            if int(X.sizes["forcing_scenario"]) != 1:
                raise ValueError("predict() supports forcing_scenario of size 1")
            X = X.isel(forcing_scenario=0, drop=True)
        time_dim = "time" if "time" in X.dims else "sample"
        n_time = int(X.sizes[time_dim])
        n_lat = int(X.sizes["lat"])
        n_lon = int(X.sizes["lon"])
        preds = []
        for t0 in range(0, n_time, time_chunk):
            t1 = min(n_time, t0 + time_chunk)
            xb = (
                X.isel({time_dim: slice(t0, t1)})
                .to_array(dim="feature")
                .transpose("feature", time_dim, "lat", "lon")
                .values.astype(np.float64, copy=False)
            )
            xb = np.transpose(xb, (2, 3, 1, 0))  # (lat, lon, T, feat)
            # (lat, lon, T, targ) = xb @ coef + intercept
            yb = np.einsum("abtf,abfg->abtg", xb, self.coef_) + self.intercept_[:, :, None, :]
            yb = np.transpose(yb, (2, 0, 1, 3))  # (T, lat, lon, targ)
            chunk = {var: (("time", "lat", "lon"), yb[:, :, :, i].astype(np.float32))
                     for i, var in enumerate(self.target_vars)}
            coords = {time_dim: X[time_dim].isel({time_dim: slice(t0, t1)}),
                      "lat": X["lat"], "lon": X["lon"]}
            preds.append(xr.Dataset(chunk, coords=coords))
        out = xr.concat(preds, dim=time_dim)
        return out

    def save(self, path):
        np.savez(path, coef=self.coef_, intercept=self.intercept_,
                 feature_vars=np.array(self.feature_vars),
                 target_vars=np.array(self.target_vars))

    @classmethod
    def load(cls, path, alpha=1.0):
        m = cls(alpha=alpha)
        z = np.load(path, allow_pickle=True)
        m.coef_ = z["coef"]
        m.intercept_ = z["intercept"]
        m.feature_vars = [str(v) for v in z["feature_vars"]]
        m.target_vars = [str(v) for v in z["target_vars"]]
        return m
