"""
Fast same-grid validator utilities.

This module provides a performance-oriented validation path for the case where
nowcast and observation datasets already share the same spatial grid/domain and
timestamps are expected to match exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def _parse_nowcast_timestamp(path: Path) -> pd.Timestamp | None:
    name = path.stem
    if not name.startswith("SolarNowcast_"):
        return None
    raw = name.replace("SolarNowcast_", "")
    try:
        return pd.to_datetime(raw, format="%Y%m%d%H%M")
    except ValueError:
        return None


def _parse_observation_timestamp(path: Path) -> pd.Timestamp | None:
    name = path.stem
    if not name.startswith("NetCDF4_sds_"):
        return None
    raw = name.replace("NetCDF4_sds_", "")
    try:
        return pd.to_datetime(raw, format="%Y-%m-%dT%H_%M_%SZ")
    except ValueError:
        return None


def _filter_files_by_time(
    files: list[Path],
    parser,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> list[Path]:
    selected: list[Path] = []
    for path in files:
        ts = parser(path)
        if ts is None:
            continue
        if start_date <= ts <= end_date:
            selected.append(path)
    return sorted(selected)


@dataclass(slots=True)
class FastSameGridNowcastLoader:
    """Load nowcast files with low metadata overhead."""

    data_dir: str

    def __post_init__(self) -> None:
        self.data_dir = str(Path(self.data_dir))

    @property
    def _dir(self) -> Path:
        return Path(self.data_dir)

    def _preprocess_nowcast(self, ds: xr.Dataset) -> xr.Dataset:
        source = Path(ds.encoding["source"])
        initialization_time = _parse_nowcast_timestamp(source)
        if initialization_time is None:
            raise ValueError(f"Could not parse init time from filename: {source.name}")

        valid_times = ds["time"].values
        lead_times = valid_times - initialization_time.to_datetime64()

        ds = ds.assign_coords(time=("time", lead_times))
        ds = ds.rename({"time": "lead_time"})
        ds = ds.expand_dims(initialization_time=[initialization_time.to_datetime64()])
        ds = ds.assign_coords(
            valid_time=(("initialization_time", "lead_time"), [valid_times])
        )
        return ds

    def load_data(self, start_date, end_date) -> xr.Dataset:
        start_date = pd.Timestamp(start_date)
        end_date = pd.Timestamp(end_date)

        all_files = list(self._dir.glob("SolarNowcast_*.nc"))
        files = _filter_files_by_time(
            all_files,
            _parse_nowcast_timestamp,
            start_date,
            end_date,
        )

        if not files:
            if not all_files:
                raise ValueError(f"No nowcast files found in {self._dir}")
            timestamps = [
                ts for ts in (_parse_nowcast_timestamp(path) for path in all_files) if ts is not None
            ]
            if not timestamps:
                raise ValueError(f"No parseable nowcast files found in {self._dir}")
            raise ValueError(
                "No nowcast files found in requested interval "
                f"{start_date} to {end_date}. Available range: "
                f"{min(timestamps)} to {max(timestamps)}."
            )

        print(f"  Found {len(files)} nowcast files from {start_date} to {end_date}.")

        return xr.open_mfdataset(
            [str(path) for path in files],
            combine="nested",
            concat_dim="initialization_time",
            preprocess=self._preprocess_nowcast,
            engine="h5netcdf",
            parallel=True,
            chunks={
                "initialization_time": 8,
                "lead_time": 32,
                "lat": 128,
                "lon": 128,
            },
        )


@dataclass(slots=True)
class FastSameGridObservationLoader:
    """Load observation files with low metadata overhead."""

    data_dir: str

    def __post_init__(self) -> None:
        self.data_dir = str(Path(self.data_dir))

    @property
    def _dir(self) -> Path:
        return Path(self.data_dir)

    @staticmethod
    def _preprocess_observation(ds: xr.Dataset) -> xr.Dataset:
        if "crs" in ds:
            ds = ds.drop_vars("crs")
        if "y" in ds.dims and "x" in ds.dims:
            ds = ds.rename({"y": "lat", "x": "lon"})
        return ds

    def load_data(self, start_date, end_date) -> xr.Dataset:
        start_date = pd.Timestamp(start_date)
        end_date = pd.Timestamp(end_date)

        all_files = list(self._dir.glob("NetCDF4_sds_*.nc"))
        files = _filter_files_by_time(
            all_files,
            _parse_observation_timestamp,
            start_date.floor("15min"),
            end_date.ceil("15min"),
        )

        if not files:
            if not all_files:
                raise ValueError(f"No observation files found in {self._dir}")
            timestamps = [
                ts
                for ts in (_parse_observation_timestamp(path) for path in all_files)
                if ts is not None
            ]
            if not timestamps:
                raise ValueError(f"No parseable observation files found in {self._dir}")
            raise ValueError(
                "No observation files found in requested interval "
                f"{start_date} to {end_date}. Available range: "
                f"{min(timestamps)} to {max(timestamps)}."
            )

        print(
            "  Loading "
            f"{len(files)} observation files from {start_date} to {end_date}"
        )

        ds = xr.open_mfdataset(
            [str(path) for path in files],
            combine="by_coords",
            preprocess=self._preprocess_observation,
            engine="h5netcdf",
            parallel=True,
            chunks={"time": 256, "lat": 128, "lon": 128},
        )
        return ds.sel(time=slice(start_date, end_date)).sortby("time")


class FastSameGridScoreCalculator:
    """Align nowcasts/observations on exact times and compute by-init scores."""

    def __init__(
        self,
        nowcast_data: xr.Dataset,
        observation_data: xr.Dataset,
        nowcast_ghi_var: str,
        obs_ghi_var: str,
        obs_cs_ghi_var: str,
    ) -> None:
        self.nowcast_data = nowcast_data
        self.observation_data = observation_data
        self.nowcast_ghi_var = nowcast_ghi_var
        self.obs_ghi_var = obs_ghi_var
        self.obs_cs_ghi_var = obs_cs_ghi_var
        self.aligned_data: xr.Dataset | None = None

    def _get_nowcast_var(self) -> xr.DataArray:
        nowcast = self.nowcast_data[self.nowcast_ghi_var]
        if "ensemble" in nowcast.dims:
            nowcast = nowcast.isel(ensemble=0, drop=True)
        return nowcast

    def _assert_same_grid(self, nowcast: xr.DataArray, obs: xr.Dataset) -> None:
        for dim in ("lat", "lon"):
            if dim not in nowcast.dims or dim not in obs.dims:
                raise ValueError(
                    f"Expected '{dim}' dimension in both nowcast and observation data"
                )
            if nowcast.sizes[dim] != obs.sizes[dim]:
                raise ValueError(
                    f"Grid mismatch on '{dim}': nowcast={nowcast.sizes[dim]}, "
                    f"obs={obs.sizes[dim]}"
                )

            nowcast_coord = np.asarray(nowcast[dim].values)
            obs_coord = np.asarray(obs[dim].values)
            if not np.array_equal(nowcast_coord, obs_coord):
                raise ValueError(
                    f"Coordinate mismatch on '{dim}'; fast same-grid mode requires exact match"
                )

    def align_data(self) -> xr.Dataset:
        nowcast = self._get_nowcast_var()
        obs_source = self.observation_data

        self._assert_same_grid(nowcast, obs_source)

        valid_time = self.nowcast_data["valid_time"]
        flat_valid_times = np.asarray(valid_time.values).reshape(-1)

        obs_time_values = np.asarray(obs_source["time"].values)
        missing_times = np.setdiff1d(np.unique(flat_valid_times), np.unique(obs_time_values))
        if missing_times.size > 0:
            raise ValueError(
                "Exact-time alignment failed: missing observation timestamps for "
                f"{missing_times.size} nowcast valid times. "
                f"First missing: {missing_times[0]}"
            )

        # Exact-time lookup with the same ordering as flattened valid_time.
        selected = obs_source.sel(time=xr.DataArray(flat_valid_times, dims=("sample",)))

        n_init = nowcast.sizes["initialization_time"]
        n_lead = nowcast.sizes["lead_time"]
        n_lat = nowcast.sizes["lat"]
        n_lon = nowcast.sizes["lon"]

        obs_data = selected[self.obs_ghi_var].data.reshape((n_init, n_lead, n_lat, n_lon))
        cs_data = selected[self.obs_cs_ghi_var].data.reshape((n_init, n_lead, n_lat, n_lon))

        obs_aligned = xr.DataArray(
            obs_data,
            dims=("initialization_time", "lead_time", "lat", "lon"),
            coords={
                "initialization_time": nowcast.initialization_time,
                "lead_time": nowcast.lead_time,
                "lat": nowcast.lat,
                "lon": nowcast.lon,
            },
            name="observation",
        )
        cs_aligned = xr.DataArray(
            cs_data,
            dims=("initialization_time", "lead_time", "lat", "lon"),
            coords={
                "initialization_time": nowcast.initialization_time,
                "lead_time": nowcast.lead_time,
                "lat": nowcast.lat,
                "lon": nowcast.lon,
            },
            name="clearsky",
        )

        # Enforce a shared chunk layout before score math to avoid dask blockwise
        # chunk-splitting blowups when subtracting nowcast and observation arrays.
        lead_chunk = int(nowcast.sizes["lead_time"])
        chunk_spec = {
            "initialization_time": 8,
            "lead_time": lead_chunk,
            "lat": 128,
            "lon": 128,
        }
        nowcast = nowcast.chunk(chunk_spec)
        obs_aligned = obs_aligned.chunk(chunk_spec)
        cs_aligned = cs_aligned.chunk(chunk_spec)

        self.aligned_data = xr.Dataset(
            {
                "nowcast": nowcast,
                "observation": obs_aligned,
                "clearsky": cs_aligned,
            }
        ).assign_coords(
            valid_time=(("initialization_time", "lead_time"), valid_time.data)
        )
        return self.aligned_data

    def calculate_mae_by_init(self) -> xr.DataArray:
        if self.aligned_data is None:
            raise RuntimeError("Call .align_data() first.")
        abs_err = np.abs(self.aligned_data["nowcast"] - self.aligned_data["observation"])
        out = abs_err.mean(dim=["lat", "lon"])
        out.name = "mae_by_init"
        return out

    def calculate_rmse_by_init(self) -> xr.DataArray:
        if self.aligned_data is None:
            raise RuntimeError("Call .align_data() first.")
        sq_err = (self.aligned_data["nowcast"] - self.aligned_data["observation"]) ** 2
        out = np.sqrt(sq_err.mean(dim=["lat", "lon"]))
        out.name = "rmse_by_init"
        return out
