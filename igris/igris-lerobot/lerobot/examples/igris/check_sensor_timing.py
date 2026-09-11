"""Inspect host readiness timing saved with --robot.record_timing=true.

Usage: uv run --no-sync python examples/igris/check_sensor_timing.py DATASET_ROOT
These timestamps measure host delivery/processing, not physical exposure or ADC scan time.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds


def check_dataset(root: Path) -> None:
    source = ds.dataset(root / "data", format="parquet")
    sensors = sorted(name for name in source.schema.names if name.endswith("_receive_time_s"))
    bundle_key = "observation.sensor_bundle_time_s"
    if not sensors or bundle_key not in source.schema.names:
        raise ValueError("Dataset has no sensor timing; record with --robot.record_timing=true")
    nominal_fps = json.loads((root / "meta/info.json").read_text())["fps"]
    data = source.to_table(columns=["episode_index", "frame_index", bundle_key, *sensors]).to_pandas()
    for episode, rows in data.groupby("episode_index", sort=True):
        rows = rows.sort_values("frame_index")
        if len(rows) < 2:
            raise ValueError(f"Episode {episode} needs at least two frames")
        bundle = np.stack(rows[bundle_key]).astype(np.float64).ravel()
        stamps = np.column_stack([np.stack(rows[name]).ravel() for name in sensors]).astype(np.float64)
        intervals = np.diff(bundle)
        if not np.isfinite(stamps).all() or not np.isfinite(bundle).all() or np.any(intervals <= 0):
            raise ValueError(f"Episode {episode} has invalid host timestamps")
        if np.any(np.diff(stamps, axis=0) < 0) or np.any(stamps > bundle[:, None]):
            raise ValueError(f"Episode {episode} has inconsistent sensor timestamps")
        duration = bundle[-1] - bundle[0]
        print(f"Episode {episode}: {len(rows)} rows; target={nominal_fps} Hz; "
              f"measured bundle rate={(len(rows) - 1) / duration:.2f} Hz")
        print(f"  Bundle interval ms: p50/p95/max={np.median(intervals)*1000:.2f}/"
              f"{np.percentile(intervals, 95)*1000:.2f}/{intervals.max()*1000:.2f}")
        for i, name in enumerate(sensors):
            delta = np.diff(stamps[:, i])
            age = (bundle - stamps[:, i]) * 1000
            label = name.removeprefix("observation.").removesuffix("_receive_time_s")
            print(f"  {label}: recorded fresh samples={np.count_nonzero(delta > 0) / duration:.2f} Hz; "
                  f"reused={np.count_nonzero(delta == 0)}/{len(delta)}; "
                  f"ready-age p95/max={np.percentile(age, 95):.2f}/{age.max():.2f} ms")
        skew = np.ptp(stamps, axis=1) * 1000
        print(f"  Host readiness skew ms: p50/p95/max={np.median(skew):.2f}/"
              f"{np.percentile(skew, 95):.2f}/{skew.max():.2f}")
    print("Fresh-sample rate is measured in saved rows, not the device's native sampling rate.\n"
          "Readiness skew excludes camera/codec latency and tactile scan/filter delay; "
          "it does not establish physical synchronization.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    check_dataset(parser.parse_args().root)
