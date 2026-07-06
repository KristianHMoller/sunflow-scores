"""
run_validation_fast_samegrid.py - Fast same-grid solar nowcast validation

This script is an optimized path for the specific case where nowcast and
observation datasets are already on the same grid/domain with matching 15-minute
timestamps.

It writes one CSV per run day to match downstream plotting workflows:
    scores_YYYYMMDD.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import dask
import numpy as np
import pandas as pd
import xarray as xr

project_root = Path(__file__).resolve().parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from sunflow_scores.validator_fast_samegrid import (
    FastSameGridNowcastLoader,
    FastSameGridObservationLoader,
    FastSameGridScoreCalculator,
)


dask.config.set(scheduler="threads")


def _fmt_seconds(seconds: float) -> str:
    return f"{seconds:8.2f}s"


def _print_timing_summary(stage_times: dict[str, float]) -> None:
    print("Timing summary:")
    width = max(len(name) for name in stage_times)
    for name, seconds in stage_times.items():
        print(f"  {name.ljust(width)} : {_fmt_seconds(seconds)}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fast same-grid validation for solar nowcasts against satellite observations."
        )
    )
    parser.add_argument(
        "--start",
        required=True,
        help="First nowcast initialization time, e.g. 2026-02-01",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="Last nowcast initialization time, e.g. 2026-02-28 23:45",
    )
    parser.add_argument(
        "--nwc-dir",
        required=True,
        help="Directory containing nowcast files",
    )
    parser.add_argument(
        "--obs-dir",
        required=True,
        help="Directory containing observation files",
    )
    parser.add_argument(
        "--output-dir",
        default="results",
        help="Directory to write output CSV files (default: ./results/)",
    )
    parser.add_argument(
        "--nowcast_ghi_var",
        type=str,
        default="probabilistic_advection",
        help="Name of the GHI variable in the nowcast files",
    )
    parser.add_argument(
        "--obs_ghi_var",
        type=str,
        default="sds",
        help="Name of the GHI variable in the observation files",
    )
    parser.add_argument(
        "--obs_cs_ghi_var",
        type=str,
        default="sds_cs",
        help="Name of the clear-sky GHI variable in the observation files",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stage_times: dict[str, float] = {}

    nwc_start = pd.Timestamp(args.start)
    nwc_end = pd.Timestamp(args.end)

    if nwc_start == nwc_start.normalize():
        nwc_start = nwc_start.normalize()
    if nwc_end == nwc_end.normalize():
        nwc_end = nwc_end.normalize() + pd.Timedelta(hours=23, minutes=45)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    date_tag = nwc_start.strftime("%Y%m%d")

    print(f"\n{'=' * 60}")
    print("  Fast Same-Grid Validation Run")
    print(f"  Nowcasts : {nwc_start} -> {nwc_end}")
    print(f"  Output   : {output_dir}/")
    print(f"{'=' * 60}\n")

    def _skip_day(message: str) -> None:
        print(f"  SKIP: {message}")
        print("  Finished in 0.0 min")
        print(f"{'=' * 60}\n")

    t0 = time.perf_counter()

    # 1. Load nowcasts
    t_step = time.perf_counter()
    print("Step 1/4 - Loading nowcasts...")
    nwc_loader = FastSameGridNowcastLoader(data_dir=args.nwc_dir)
    try:
        nowcast_ds = nwc_loader.load_data(nwc_start, nwc_end)
    except ValueError as exc:
        _skip_day(str(exc))
        return
    stage_times["nowcast/open_mfdataset"] = time.perf_counter() - t_step

    t_ranges = time.perf_counter()
    nwc_init_min, nwc_init_max, nwc_valid_min, nwc_valid_max = dask.compute(
        nowcast_ds.initialization_time.min(),
        nowcast_ds.initialization_time.max(),
        nowcast_ds.valid_time.min(),
        nowcast_ds.valid_time.max(),
    )
    stage_times["nowcast/minmax checks"] = time.perf_counter() - t_ranges

    print(f"  Loaded nowcast init range: {nwc_init_min.values} to {nwc_init_max.values}")
    print(
        "  Loaded nowcast valid_time range: "
        f"{nwc_valid_min.values} to {nwc_valid_max.values}"
    )
    print(
        f"  {nowcast_ds.sizes['initialization_time']} runs x "
        f"{nowcast_ds.sizes['lead_time']} lead steps loaded "
        f"({time.perf_counter() - t_step:.1f}s)\n"
    )
    stage_times["step1/total"] = time.perf_counter() - t_step

    # 2. Load observations for nowcast valid-time window
    t_step = time.perf_counter()
    print("Step 2/4 - Loading observations...")

    t_window = time.perf_counter()
    obs_start = pd.Timestamp(nwc_valid_min.values) - pd.Timedelta(minutes=15)
    obs_end = pd.Timestamp(nwc_valid_max.values) + pd.Timedelta(minutes=15)
    stage_times["obs/window from nowcast"] = time.perf_counter() - t_window

    obs_loader = FastSameGridObservationLoader(data_dir=args.obs_dir)
    t_obs_open = time.perf_counter()
    try:
        obs_ds = obs_loader.load_data(obs_start, obs_end)
    except ValueError as exc:
        _skip_day(str(exc))
        return
    stage_times["obs/open_mfdataset"] = time.perf_counter() - t_obs_open

    t_obs_ranges = time.perf_counter()
    obs_min, obs_max = dask.compute(obs_ds.time.min(), obs_ds.time.max())
    stage_times["obs/minmax checks"] = time.perf_counter() - t_obs_ranges
    print(f"  Loaded obs time range: {obs_min.values} to {obs_max.values}")
    print(
        f"  {obs_ds.sizes['time']} observation timesteps loaded "
        f"({time.perf_counter() - t_step:.1f}s)\n"
    )
    stage_times["step2/total"] = time.perf_counter() - t_step

    # 3. Align lazily using exact-time same-grid assumptions
    t_step = time.perf_counter()
    print("Step 3/4 - Aligning data (exact-time, same-grid mode)...")
    scorer = FastSameGridScoreCalculator(
        nowcast_ds,
        obs_ds,
        nowcast_ghi_var=args.nowcast_ghi_var,
        obs_ghi_var=args.obs_ghi_var,
        obs_cs_ghi_var=args.obs_cs_ghi_var,
    )
    try:
        scorer.align_data()
    except ValueError as exc:
        _skip_day(str(exc))
        return
    print(f"  Done ({time.perf_counter() - t_step:.1f}s)\n")
    stage_times["align/exact_samegrid"] = time.perf_counter() - t_step
    stage_times["step3/total"] = stage_times["align/exact_samegrid"]

    # 4. Compute scores and write CSV
    t_step = time.perf_counter()
    print("Step 4/4 - Calculating scores and saving...")

    t_prepare = time.perf_counter()
    mae_by_init_lazy = scorer.calculate_mae_by_init()
    rmse_by_init_lazy = scorer.calculate_rmse_by_init()
    stage_times["scores/build graph"] = time.perf_counter() - t_prepare

    t_compute = time.perf_counter()
    mae_by_init, rmse_by_init = dask.compute(mae_by_init_lazy, rmse_by_init_lazy)
    stage_times["scores/compute mae+rmse"] = time.perf_counter() - t_compute

    t_scores_ds = time.perf_counter()
    scores_ds = xr.Dataset({"mae_by_init": mae_by_init, "rmse_by_init": rmse_by_init})
    stage_times["scores/build dataset"] = time.perf_counter() - t_scores_ds

    out_path = output_dir / f"scores_{date_tag}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"  Writing by-init CSV to {out_path}")
    t_to_df = time.perf_counter()
    df = scores_ds.to_dataframe().reset_index()
    stage_times["csv/to_dataframe"] = time.perf_counter() - t_to_df

    t_lead_convert = time.perf_counter()
    df["lead_time_minutes"] = (df["lead_time"] / np.timedelta64(1, "m")).astype(
        "int32"
    )

    # Keep output schema close to the legacy validator CSV for direct comparison.
    if "ensemble" not in df.columns:
        ensemble_value = 0
        nowcast_var = scorer.nowcast_data[args.nowcast_ghi_var]
        if "ensemble" in nowcast_var.coords:
            coord_values = np.asarray(nowcast_var.coords["ensemble"].values)
            if coord_values.size > 0:
                ensemble_value = int(coord_values[0])
        df.insert(1, "ensemble", ensemble_value)

    df = df.drop(columns=["lead_time"])
    stage_times["csv/lead_time conversion"] = time.perf_counter() - t_lead_convert

    t_write_csv = time.perf_counter()
    df.to_csv(out_path, index=False)
    stage_times["csv/write"] = time.perf_counter() - t_write_csv

    print(f"  ALL METRICS -> {out_path}")
    print(f"  ({time.perf_counter() - t_step:.1f}s)\n")
    stage_times["step4/total"] = time.perf_counter() - t_step

    total = time.perf_counter() - t0
    stage_times["run/total"] = total

    _print_timing_summary(stage_times)

    print(f"{'=' * 60}")
    print(f"  Finished in {total / 60:.1f} min")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
