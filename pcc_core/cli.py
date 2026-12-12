"""Command line: batch-process survey videos into per-slab distress CSVs.

    ./pcc run -i data/Alameda2025-11-02 --gpus 0,1              # all videos in a folder
    ./pcc run -i data/Alameda2025-11-02/GX010225_cropped.mp4    # one video
    ./pcc run -i data/Alameda2025-11-02 --pattern '*_cropped.mp4' --dry-run

See pcc_core/README.md for details.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .config import PROJECT_ROOT, load_config

VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.avi', '.flv', '.wmv', '.mpeg'}
log = logging.getLogger('pcc_core')


def find_videos(inputs: list[str], pattern: str = '*') -> list[Path]:
    """Video files given directly, plus those found recursively in folders (folder files filtered by `pattern`)."""
    found: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found += sorted(f for f in p.rglob(pattern) if f.is_file() and f.suffix.lower() in VIDEO_EXTS)
        elif p.is_file():
            found.append(p)
        else:
            raise FileNotFoundError(f"Input not found: {p}")
    seen, out = set(), []
    for f in found:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


def default_project(inputs: list[str]) -> str:
    """Project name when --project is not given: the first input folder's name, or a video's parent folder."""
    p = Path(inputs[0]).resolve()
    return (p if p.is_dir() else p.parent).name or 'project'


def output_dirs(videos: list[Path], project_dir: Path) -> dict[Path, Path]:
    """One folder per video, named by file stem (parent folder prefixed if two stems collide)."""
    stems: dict[str, int] = {}
    for v in videos:
        stems[v.stem] = stems.get(v.stem, 0) + 1
    return {v: project_dir / (v.stem if stems[v.stem] == 1 else f"{v.parent.name}_{v.stem}") for v in videos}


# ---------------------------------------------------------------- worker side
_WORKER_GPU: str | None = None


def _init_worker(gpu_queue) -> None:
    global _WORKER_GPU
    _WORKER_GPU = gpu_queue.get()
    if _WORKER_GPU != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = _WORKER_GPU


def _run_one(video: str, out_dir: str, cfg_kwargs: dict, opts: dict) -> tuple[str, str, float, str]:
    """Process one video in a worker. Returns (video, status, seconds, message)."""
    from .pipeline import process_video
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler = logging.FileHandler(out / 'process.log', mode='w')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s', '%H:%M:%S'))
    root.addHandler(handler)
    root.setLevel(opts['log_level'])
    try:
        cfg = load_config(cfg_kwargs.pop('config', None), **cfg_kwargs)
        device = 'cpu' if _WORKER_GPU == 'cpu' else None
        csv_path = process_video(video, out, cfg, device=device, gps_source=opts.get('gps_source'),
                                 show=opts['show'], save_video=opts['save_video'])
        n = sum(1 for _ in open(csv_path)) - 1
        return video, 'ok', time.time() - t0, f"{n} slabs (gpu {_WORKER_GPU})"
    except Exception as exc:  # keep the batch going; details go to process.log
        logging.error("Failed: %s\n%s", exc, traceback.format_exc())
        return video, 'failed', time.time() - t0, f"{type(exc).__name__}: {exc}"
    finally:
        handler.close()
        root.removeHandler(handler)


# ---------------------------------------------------------------- main side
def merge_csvs(csv_paths: list[Path], out_path: Path) -> int:
    rows, header = 0, None
    with open(out_path, 'w', newline='', encoding='utf-8') as f:
        writer = None
        for p in csv_paths:
            with open(p, newline='', encoding='utf-8') as src:
                reader = csv.DictReader(src)
                if header is None:
                    header = reader.fieldnames
                    writer = csv.DictWriter(f, fieldnames=header)
                    writer.writeheader()
                elif reader.fieldnames != header:
                    raise ValueError(f"{p} has different columns from {csv_paths[0]}")
                for r in reader:
                    # overlay paths become relative to the project folder
                    if r.get('overlay_image'):
                        r['overlay_image'] = f"{p.parent.name}/{r['overlay_image']}"
                    writer.writerow(r)
                    rows += 1
    return rows


def _slab_mode_of(out_dir: Path) -> str:
    """Slab mode a finished video was made with: run.json's slab_mode; results from before slab_mode existed
    (no slab_mode in run.json) were made by the tracker."""
    try:
        return json.loads((out_dir / 'run.json').read_text()).get('slab_mode', 'tracker')
    except (OSError, ValueError):
        return 'tracker'


def cmd_run(args) -> int:
    videos = find_videos(args.input, args.pattern)
    if not videos:
        print(f"No video files found in {' '.join(args.input)} (pattern {args.pattern!r}).", file=sys.stderr)
        return 1
    args.project = args.project or default_project(args.input)
    project_dir = Path(args.output_root) / args.project
    dirs = output_dirs(videos, project_dir)
    if args.gps_source and len(videos) != 1:
        print("--gps-source can only be used with a single video.", file=sys.stderr)
        return 2

    cfg_kwargs = dict(config=args.config, weights=args.weights, frame_stride=args.frame_stride,
                      target_fps=args.target_fps, slab_mode=args.slab_mode,
                      save_overlays=False if args.no_overlays else None,
                      save_labels=True if args.save_labels else None, label_every=args.label_every,
                      label_skip_empty=True if args.skip_empty else None)
    opts = dict(show=args.show, save_video=args.save_video, gps_source=args.gps_source,
                log_level=getattr(logging, args.log_level.upper()))
    cfg = load_config(cfg_kwargs['config'], **{k: v for k, v in cfg_kwargs.items() if k != 'config'})  # fail fast

    def done(v: Path) -> bool:   # a finished video is redone if labels are now wanted but were not exported
        return ((dirs[v] / 'slabs.csv').exists()
                and (not cfg.save_labels or (dirs[v] / 'labels' / 'detections.csv').exists())
                and _slab_mode_of(dirs[v]) == cfg.slab_mode)

    todo = [v for v in videos if args.force or not done(v)]
    skipped = len(videos) - len(todo)
    gpus = ['cpu'] if args.gpus == 'cpu' else [g.strip() for g in args.gpus.split(',') if g.strip()]
    workers = 1 if args.show else max(1, min(len(todo), len(gpus) * args.jobs_per_gpu))
    print(f"{len(videos)} video(s) found, {skipped} already done, {len(todo)} to process "
          f"on {workers} worker(s) [gpus: {','.join(gpus)}] -> {project_dir}")
    if args.dry_run:
        for v in videos:
            print(f"  {'process' if v in todo else 'skip   '}  {v}  ->  {dirs[v]}")
        print("Dry run: nothing processed.")
        return 0
    project_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    t0 = time.time()
    if todo:
        ctx = mp.get_context('spawn')
        gpu_queue = ctx.Manager().Queue()
        for i in range(workers):
            gpu_queue.put(gpus[i % len(gpus)])
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker,
                                 initargs=(gpu_queue,)) as pool:
            futs = [pool.submit(_run_one, str(v), str(dirs[v]), dict(cfg_kwargs), opts) for v in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                video, status, secs, msg = fut.result()
                print(f"[{i}/{len(todo)}] {status:6s} {Path(video).name}  {secs:6.1f}s  {msg}")
                if status != 'ok':
                    failures.append((video, msg))

    done = [dirs[v] / 'slabs.csv' for v in videos if (dirs[v] / 'slabs.csv').exists()]
    merged = project_dir / 'all_slabs.csv'
    n_rows = merge_csvs(done, merged) if done else 0
    elapsed = time.time() - t0
    summary = (f"PCC processing '{args.project}': {len(todo) - len(failures)} processed, {skipped} skipped, "
               f"{len(failures)} failed; {n_rows} slabs in {merged} ({elapsed / 60:.1f} min)")
    print(summary)
    for video, msg in failures:
        print(f"  FAILED {video}: {msg}  (see {dirs[Path(video)] / 'process.log'})")

    if args.email:
        try:
            sys.path.insert(0, str(PROJECT_ROOT))
            from util.email_notification import send_email
            body = summary + ''.join(f"\nFAILED {v}: {m}" for v, m in failures)
            send_email(args.email, f"PCC processing done: {args.project}", body)
            print(f"Email sent to {args.email}")
        except Exception as exc:
            print(f"Email failed: {exc}", file=sys.stderr)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='pcc', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('run', help='process videos into per-slab CSVs')
    r.add_argument('--input', '-i', nargs='+', required=True, help='video files and/or folders (searched recursively)')
    r.add_argument('--project', '-p', help='results go to <output-root>/<project>/ (default: name of the input folder)')
    r.add_argument('--pattern', default='*',
                   help="only take folder files matching this name pattern, e.g. '*_cropped.mp4' (default: all videos)")
    r.add_argument('--dry-run', '-n', action='store_true', help='list what would be processed, then stop')
    r.add_argument('--output-root', default='output', help='default: output')
    r.add_argument('--config', help='YAML config (default: configs/default.yaml)')
    r.add_argument('--weights', help='override model weights path')
    r.add_argument('--frame-stride', help="process every Nth frame, or 'auto' = round(fps / target_fps) (config default: auto)")
    r.add_argument('--target-fps', type=float, help='processing rate used by --frame-stride auto (config default: 30)')
    r.add_argument('--gpus', default='0', help="comma-separated GPU ids, or 'cpu' (default: 0)")
    r.add_argument('--jobs-per-gpu', type=int, default=1, help='videos processed in parallel per GPU (default: 1)')
    r.add_argument('--slab-mode', choices=['joints', 'tracker'],
                   help='how slabs are divided: joints (between transverse joints) or tracker (v7) (config default: joints)')
    r.add_argument('--no-overlays', action='store_true', help='do not save per-slab overlay images')
    r.add_argument('--save-labels', action='store_true',
                   help='also export model-input frames + YOLO-seg labels to <video>/labels/ (for review/retraining)')
    r.add_argument('--label-every', type=int, metavar='N', help='with --save-labels: keep every Nth processed frame')
    r.add_argument('--skip-empty', action='store_true', help='with --save-labels: skip frames with no detections')
    r.add_argument('--save-video', action='store_true', help='also write an annotated MP4 per video')
    r.add_argument('--show', action='store_true', help='live debug window (forces one worker; ESC stops a video)')
    r.add_argument('--gps-source', help='take GPS from this file instead (single video only)')
    r.add_argument('--force', action='store_true', help='reprocess videos that already have slabs.csv')
    r.add_argument('--email', metavar='ADDRESS', help='send a completion email to this address')
    r.add_argument('--log-level', default='info', choices=['debug', 'info', 'warning', 'error'],
                   help='level for each video\'s process.log (default: info)')
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
