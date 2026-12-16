"""Audit HHAR timestamps and saved splits without regenerating any data.

Default: examine both devices and write reports under the git-ignored outputs/
directory. The replay mirrors window indexing, not low-pass filtered amplitudes.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.datasets.hhar_config import HHARConfig as cfg
from preprocess_hhar import split_at_gaps


KEYS = ["User", "Device", "gt"]
AXES = ["x", "y", "z"]
THRESHOLDS_MS = (20, 50, 100, 500)


def read_stream(path):
    """Read compact columns in chunks and retain only the activity set used by preprocessing."""
    dtypes = dict.fromkeys(KEYS, "category") | dict.fromkeys(AXES, "float32")
    chunks = []
    for chunk in pd.read_csv(path, usecols=KEYS + AXES + ["Creation_Time"],
                             dtype=dtypes, chunksize=500_000):
        chunks.append(chunk[chunk["gt"].isin(cfg.LABEL_MAPPING)])
    frame = pd.concat(chunks, ignore_index=True)
    for key in KEYS:
        frame[key] = frame[key].astype("category")
    return frame


def replay(times):
    """Reconstruct absolute timestamps at each index emitted by resample_recording."""
    grids, boundaries = [], []
    length = 0
    for segment in split_at_gaps(times, cfg.GAP_THRESHOLD_S):
        part = times[segment]
        if len(part) < 2:
            continue
        duration = part[-1] - part[0]
        if duration <= 0:
            continue
        grid = part[0] + np.arange(0., duration, 1. / cfg.TARGET_FS)
        if length:
            boundaries.append(length)
        grids.append(grid)
        length += len(grid)
    return np.concatenate(grids) if grids else np.empty(0), boundaries


def stream_stats(group):
    times = group["Creation_Time"].to_numpy(dtype=np.float64) / 1e9
    unique = np.unique(times[np.isfinite(times)])
    intervals = np.diff(unique)
    contiguous = intervals[intervals <= cfg.GAP_THRESHOLD_S]
    xyz = group[AXES].to_numpy(dtype=np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    return {
        "rows": len(times),
        "invalid_timestamps": int((~np.isfinite(times) | (times <= 0)).sum()),
        "nonfinite_xyz_rows": int((~finite).sum()),
        "duplicate_timestamps": int(np.isfinite(times).sum() - len(unique)),
        "backward_timestamps": int((np.diff(times) < 0).sum()),
        "median_hz_within_segments": float(1 / np.median(contiguous)) if len(contiguous) else None,
        "gaps": int((intervals > cfg.GAP_THRESHOLD_S).sum()),
        "max_interval_s": float(intervals.max()) if len(intervals) else None,
        "xyz_mean": xyz.mean(axis=0).tolist() if len(xyz) else None,
        "xyz_std": xyz.std(axis=0).tolist() if len(xyz) else None,
        "xyz_min": xyz.min(axis=0).tolist() if len(xyz) else None,
        "xyz_max": xyz.max(axis=0).tolist() if len(xyz) else None,
        "constant_axes": np.flatnonzero(np.ptp(xyz, axis=0) == 0).tolist() if len(xyz) else [],
        "magnitude_p50_p99": np.percentile(np.linalg.norm(xyz, axis=1), [50, 99]).tolist() if len(xyz) else None,
    }


def audit_raw(raw_dir, prefix):
    groups = []
    raw_stats = {}
    for sensor in ("accelerometer", "gyroscope"):
        path = raw_dir / f"{prefix}_{sensor}.csv"
        print(f"Đang đọc {path.name}...", flush=True)
        frame = read_stream(path)
        grouped = frame.groupby(KEYS, observed=True, sort=False)
        stats = {}
        timestamps = {}
        for key, group in grouped:
            stats[key] = stream_stats(group)
            timestamps[key] = np.unique(group["Creation_Time"].dropna().to_numpy(dtype=np.float64) / 1e9)
        raw_stats[sensor] = stats
        groups.append(timestamps)
        del frame, grouped
    acc, gyro = groups
    rows, offsets, window_maxima = [], [], []
    window_counts = Counter()
    for key in sorted(acc.keys() | gyro.keys()):
        user, device, activity = key
        row = dict(user=user, device=device, activity=activity, windows=0, gap_windows=0,
                   status="unpaired")
        for sensor, stats in raw_stats.items():
            row.update({f"{sensor}_{field}": value for field, value in stats.get(key, {}).items()})
        rows.append(row)
        if key not in acc or key not in gyro or not len(acc[key]) or not len(gyro[key]):
            continue
        start = max(acc[key][0], gyro[key][0])
        stop = min(acc[key][-1], gyro[key][-1])
        row["status"] = "no_overlap"
        if stop <= start:
            continue
        ta, ba = replay(acc[key][(acc[key] >= start) & (acc[key] <= stop)])
        tg, bg = replay(gyro[key][(gyro[key] >= start) & (gyro[key] <= stop)])
        n = min(len(ta), len(tg))
        row.update(status="too_short", acc_resampled=len(ta), gyro_resampled=len(tg),
                   truncated_points=abs(len(ta) - len(tg)))
        if n < cfg.MIN_SAMPLES:
            continue
        offset = np.abs(ta[:n] - tg[:n]) * 1000.
        windows = np.lib.stride_tricks.sliding_window_view(offset, cfg.WINDOW_SIZE)[::cfg.STRIDE]
        maxima = windows.max(axis=1)
        starts = np.arange(len(windows)) * cfg.STRIDE
        boundaries = np.array(sorted(set(ba + bg)))
        next_boundary = np.searchsorted(boundaries, starts, side="right")
        # A boundary exactly at start or end does not split a window.
        crosses = np.searchsorted(boundaries, starts + cfg.WINDOW_SIZE, side="left") > next_boundary
        row.update(status="audited", windows=len(windows), gap_windows=int(crosses.sum()),
                   initial_offset_ms=float(offset[0]), offset_ms=percentiles(offset))
        for threshold in THRESHOLDS_MS:
            row[f"windows_gt_{threshold}ms"] = int((maxima > threshold + .001).sum())
        window_counts[ord(user) - ord("a"), cfg.LABEL_MAPPING[activity]] += len(windows)
        offsets.append(offset)
        window_maxima.append(maxima)

    maxima = np.concatenate(window_maxima) if window_maxima else np.empty(0)
    summary = {
        "groups": dict(Counter(row["status"] for row in rows)),
        "windows": len(maxima),
        "gap_windows": sum(row["gap_windows"] for row in rows),
        "sample_offset_ms": percentiles(np.concatenate(offsets)) if offsets else None,
        "window_max_offset_ms": percentiles(maxima),
        "windows_gt_ms": {t: int((maxima > t + .001).sum()) for t in THRESHOLDS_MS},
    }
    return rows, summary, window_counts


def percentiles(values):
    if not len(values):
        return None
    return dict(zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist()))


def audit_processed(directory, window_counts):
    results, split_hashes = {}, {}
    expected = {"train": cfg.TRAIN_SUBJECTS, "val": cfg.VAL_SUBJECTS, "test": cfg.TEST_SUBJECTS}
    for split in (*expected, "dataset_all"):
        path = directory / f"{split}.pt"
        if not path.exists():
            results[split] = {"missing": True}
            continue
        data = torch.load(path, map_location="cpu", weights_only=True)
        x, y, subjects = (data[key].numpy() for key in ("samples", "labels", "subjects"))
        y, subjects = y.reshape(-1), subjects.reshape(-1)
        counts = Counter(zip(subjects.tolist(), y.tolist()))
        valid_shape = x.ndim == 3 and x.shape[1:] == (cfg.IN_CHANNELS, cfg.WINDOW_SIZE)
        # Compare exact windows, not just overlapping signal fragments.
        if split != "dataset_all" and valid_shape:
            split_hashes[split] = {hashlib.blake2b(row.tobytes(), digest_size=16).digest() for row in x}
        reference = {key: count for key, count in window_counts.items()
                     if split == "dataset_all" or key[0] in expected[split]}
        results[split] = {
            "shape": list(x.shape), "valid_shape": valid_shape,
            "matching_lengths": len(x) == len(y) == len(subjects),
            "nonfinite_values": int((~np.isfinite(x)).sum()),
            "invalid_labels": int((~np.isin(y, list(cfg.LABEL_MAPPING.values()))).sum()),
            "unexpected_subjects": sorted(set(subjects.tolist()) -
                                          set(expected.get(split, sum(expected.values(), [])))),
            "classes": dict(Counter(y.tolist())),
            "subject_class_counts": {f"{s}:{c}": n for (s, c), n in sorted(counts.items())},
            "replay_count_mismatches": {f"{s}:{c}": {"saved": counts[s, c], "replayed": reference.get((s, c), 0)}
                                        for s, c in sorted(counts.keys() | reference.keys())
                                        if counts[s, c] != reference.get((s, c), 0)},
        }
    results["exact_window_overlap"] = {
        f"{a}:{b}": len(split_hashes[a] & split_hashes[b])
        for i, a in enumerate(split_hashes) for b in list(split_hashes)[i + 1:]
    }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=cfg.RAW_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=cfg.PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/hhar_integrity")
    parser.add_argument("--device", choices=("phone", "watch", "both"), default="both")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for device, prefix in (("watch", "Watch"), ("phone", "Phones")):
        if args.device not in ("both", device):
            continue
        rows, raw, counts = audit_raw(args.raw_dir, prefix)
        processed = audit_processed(args.processed_dir / f"hhar_{device}", counts)
        report = {"device": device, "raw": raw, "processed": processed,
                  "method": "Replay current index pairing using Creation_Time; not a physical clock calibration."}
        report_path = args.output_dir / f"{device}_summary.json"
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        fields = list(dict.fromkeys(field for row in rows for field in row))
        with (args.output_dir / f"{device}_groups.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{device}: {json.dumps(raw)}\nBáo cáo: {report_path}", flush=True)


if __name__ == "__main__":
    main()
