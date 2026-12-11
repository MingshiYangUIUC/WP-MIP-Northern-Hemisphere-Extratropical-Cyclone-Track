"""Compile per-cyclone WP-MIP tracking CSV files — 1day cadence.

Author: Mingshi Yang
Affiliation: Department of Climate, Meteorology & Atmospheric Sciences,
             University of Illinois Urbana-Champaign

Usage:
    python organize_tracks_1day.py square 5 3 750 8

The arguments specify kernel shape, filter size, prediction mode, pressure-
gradient threshold (Pa), and number of parallel workers. Directory paths are
configured using WPMIP_DATA_ROOT / WPMIP_TRACKING_ROOT / WPMIP_REFERENCE_INDEX.
See CODE_USAGE.md for complete setup instructions.
"""

import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get("WPMIP_DATA_ROOT", "./wpmip_data")).expanduser()
ROOT = Path(os.environ.get("WPMIP_TRACKING_ROOT", str(DATA_ROOT / "_tracking"))).expanduser()
INDEX_FILE = Path(os.environ.get("WPMIP_REFERENCE_INDEX", str(DATA_ROOT / "era5_tracks/processed_data/all_tracks_idxs_v2.txt"))).expanduser()

minima_kernel_shape = 'square'
min_filter_size = 5
pred_mode = 3
gradient_threshold = 750.0  # Pa
N_CPUS = 8  # Number of parallel directory workers (override using fourth CLI argument)

# None processes all available shifts; otherwise e.g. (0, 6, 12).
SHIFTS_HOURS = None
INIT_MODES = ('fixed', 'variable')
SKIP_EXISTING = False  # False rebuilds every discovered directory with at least one CSV
# By default, missing/invalid source CSVs cause a clear error, rather than
# silently becoming -1 status rows; opt in to the legacy behavior if required.
ALLOW_MISSING_CSV = os.environ.get("WPMIP_ALLOW_MISSING_CSV", "0") == "1"
COLUMNS = ('time', 'original_step_index', 'track_step', 'lat', 'lon', 'value')


def compile_track_csvs_to_txt(indir, ntracks, out_track_txt=None, out_idx_txt=None):
    """Compile one directory with low-overhead CSV parsing and temporary outputs."""
    indir = Path(indir)
    out_track_txt = Path(out_track_txt) if out_track_txt else indir / '_all_tracks.txt'
    out_idx_txt = Path(out_idx_txt) if out_idx_txt else indir / '_all_tracks_idxs.txt'
    # Unique temporary names avoid conflicts among worker processes.
    tmp_track = out_track_txt.with_name(f'.{out_track_txt.name}.{os.getpid()}.tmp')
    tmp_idx = out_idx_txt.with_name(f'.{out_idx_txt.name}.{os.getpid()}.tmp')
    row_start, n_missing = 0, 0

    try:
        with open(tmp_track, 'w', buffering=1024 * 1024) as fout, \
             open(tmp_idx, 'w', buffering=1024 * 1024) as findex:
            for i in range(ntracks):
                csvfile = indir / f'{i:05d}.csv'
                try:
                    with open(csvfile, 'r', newline='') as f:
                        reader = csv.reader(f)
                        header = next(reader, [])
                        if all(c in header for c in COLUMNS):
                            col_idx = [header.index(c) for c in COLUMNS]
                        elif len(header) == len(COLUMNS):
                            col_idx = list(range(len(COLUMNS)))
                        else:
                            raise ValueError('Invalid CSV header')

                        lines = []
                        for row in reader:
                            if not row or not any(cell.strip() for cell in row):
                                continue
                            v = [float(row[j]) for j in col_idx]
                            lines.append(f'{int(v[0])} {int(v[1])} {int(v[2])} '
                                         f'{v[3]:.8f} {v[4]:.8f} {v[5]:.8f}\n')
                    if not lines:
                        raise ValueError('Empty CSV')
                except (OSError, ValueError, IndexError, csv.Error) as exc:
                    if not ALLOW_MISSING_CSV:
                        raise RuntimeError(f"Missing/invalid track CSV: {csvfile}: {exc}") from exc
                    lines = ['-1 -1 -1 -1.00000000 -1.00000000 -1.00000000\n']
                    n_missing += 1

                fout.writelines(lines)
                row_end = row_start + len(lines)
                findex.write(f'{row_start} {row_end}\n')
                row_start = row_end

        # Final files are not truncated during compilation.
        os.replace(tmp_track, out_track_txt)
        os.replace(tmp_idx, out_idx_txt)
    finally:
        tmp_track.unlink(missing_ok=True)
        tmp_idx.unlink(missing_ok=True)

    return row_start, n_missing


def discover_track_directories(root=ROOT, era5_only=False, config_suffix=None):
    """Find experiment directories for the requested filter/tracker configuration."""
    directories = []
    era5_pattern = re.compile(r'era5_retracked_fix-split_shift(\d+)h')
    model_pattern = re.compile(r'model_tracks_1day_fix-split_shift(\d+)h_(fixed|variable)')

    for parent in root.glob('era5_retracked_fix-split_shift*h'):
        match = era5_pattern.fullmatch(parent.name)
        if match and (SHIFTS_HOURS is None or int(match.group(1)) in SHIFTS_HOURS):
            leaf = parent / config_suffix
            if leaf.is_dir():
                directories.append((int(match.group(1)), 'ERA5', leaf))

    if not era5_only:
        for parent in root.glob('model_tracks_1day_fix-split_shift*h_*'):
            match = model_pattern.fullmatch(parent.name)
            if not match:
                continue
            shift, mode = int(match.group(1)), match.group(2)
            if (SHIFTS_HOURS is not None and shift not in SHIFTS_HOURS) or mode not in INIT_MODES:
                continue
            for leaf in parent.glob(f'*-{config_suffix}'):
                if leaf.is_dir() and leaf.name.endswith('-' + config_suffix):
                    directories.append((shift, mode, leaf))

    return sorted(directories, key=lambda x: (x[0], x[1] != 'ERA5', x[1], str(x[2])))


def process_directory(item, ntracks):
    """One independent unit of multiprocessing work: an entire directory."""
    shift, mode, indir = item
    nrows, n_missing = compile_track_csvs_to_txt(indir, ntracks)
    return shift, mode, str(indir), nrows, n_missing


def main(era5_only=False):
    args = sys.argv[1:]
    if len(args) not in (0, 3, 4, 5):
        raise SystemExit(f'Usage: {sys.argv[0]} [MINIMA_KERNEL_SHAPE MIN_FILTER_SIZE PRED_MODE [GRADIENT_THRESHOLD_PA N_CPUS]]')

    kernel, size, mode = minima_kernel_shape, min_filter_size, pred_mode
    gt, n_cpus = gradient_threshold, N_CPUS
    if len(args) >= 3:
        kernel, size, mode = args[0].lower(), int(args[1]), int(args[2])
    if len(args) == 4:
        n_cpus = int(args[3])  # legacy four-argument call
    if len(args) == 5:
        gt, n_cpus = float(args[3]), int(args[4])
    if kernel not in ('circle', 'square'):
        raise ValueError('minima_kernel_shape must be circle or square.')
    if size < 1 or size % 2 == 0:
        raise ValueError('min_filter_size must be a positive odd integer.')
    if mode not in (0, 1, 2, 3):
        raise ValueError('pred_mode must be 0, 1, 2 or 3.')
    if n_cpus < 1:
        raise ValueError('N_CPUS must be >= 1.')
    if not np.isfinite(gt) or gt < 0:
        raise ValueError('gradient_threshold must be a finite, nonnegative value in Pa.')

    config_suffix = f'mks_{kernel}-mfs_{size}-pm_{mode}-gt_{gt:g}'
    if not INDEX_FILE.is_file():
        raise FileNotFoundError(f"Missing reference index: {INDEX_FILE}. See CODE_USAGE.md.")
    ntracks = len(np.loadtxt(INDEX_FILE, dtype=np.int64, ndmin=2))
    directories = discover_track_directories(era5_only=era5_only, config_suffix=config_suffix)
    pending, skipped = [], 0

    for item in directories:
        indir = item[2]
        out_track, out_idx = indir / '_all_tracks.txt', indir / '_all_tracks_idxs.txt'
        if SKIP_EXISTING and all(f.is_file() and f.stat().st_size > 0 for f in (out_track, out_idx)):
            skipped += 1
            continue
        if not any(indir.glob('[0-9][0-9][0-9][0-9][0-9].csv')):
            skipped += 1
            continue
        pending.append(item)

    workers = min(n_cpus, len(pending))
    print(f'Config={config_suffix}, ERA5 reference tracks={ntracks}', flush=True)
    print(f'Discovered={len(directories)}, pending={len(pending)}, skipped={skipped}, workers={workers}', flush=True)
    if not pending:
        return

    errors = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_directory, item, ntracks): item for item in pending}
        for completed, future in enumerate(as_completed(futures), 1):
            shift, mode, indir = futures[future]
            try:
                _, _, _, nrows, missing = future.result()
                print(f'[{completed}/{len(pending)}] shift={shift}h {mode}: {indir.name}, '
                      f'rows={nrows}, missing/bad={missing}', flush=True)
            except Exception as exc:
                errors.append(str(indir))
                print(f'[{completed}/{len(pending)}] ERROR {indir}: {exc}', flush=True)

    print(f'Done: {len(pending) - len(errors)} compiled, {skipped} skipped, {len(errors)} failed.', flush=True)
    if errors:
        raise RuntimeError(f'Failed to compile {len(errors)} directories: {errors}')


if __name__ == '__main__':
    main(era5_only=False)
