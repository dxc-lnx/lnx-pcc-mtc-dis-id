"""Client deliverables: copy a project's pcc_core results into deliverables/<project>/ with a Google Earth map.

    venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02
    venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02 --kmz --force
    make deliver PROJECT=Alameda2025-11-02 ARGS="--kmz"

See pcc_core/README.md, section "Deliverables for clients".
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .cli import merge_csvs
from .config import DIVIDED_COLUMNS, SLAB_COLUMNS
from .counting import divided_slab_columns, shattered_counts
from .kml import SlabPoint, VideoTrack, build_kml, verify_kml_image_hrefs, write_kmz


class DeliverablesError(Exception):
    """A problem that stops the delivery (missing project, nothing finished, destination exists)."""


@dataclass
class Summary:
    dest: Path
    videos: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)      # no slabs.csv: failed or unfinished
    no_gps: list[str] = field(default_factory=list)
    missing_images: int = 0
    slabs: int = 0
    kml: Path | None = None
    kmz: Path | None = None
    kmz_bytes: int = 0
    bundle_bytes: int = 0
    bad_hrefs: list[str] = field(default_factory=list)
    map_features: dict[str, int] = field(default_factory=dict)   # stars, lines, slab_icons
    reviewed: dict[str, tuple[int, int]] = field(default_factory=dict)   # video -> (slabs marked reviewed, slabs)


REVIEWED_CSV = Path('review') / 'slabs_reviewed.csv'
REVIEW_STATUS = Path('review') / 'review_status.json'


def load_video_results(video_dir: Path) -> list[dict]:
    """Per-slab rows for one video: the review app's review/slabs_reviewed.csv when it exists, else slabs.csv."""
    src = video_dir / REVIEWED_CSV if (video_dir / REVIEWED_CSV).is_file() else video_dir / 'slabs.csv'
    with open(src, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:   # results from before the Divided_slab columns: compute them from the row's counts
        if any(c not in r for c in DIVIDED_COLUMNS):
            r.update({c: str(v) for c, v in divided_slab_columns({k: _int(v) for k, v in r.items()}).items()})
        shattered_counts(r)   # also rows written before the shattered-slab rule
    return rows


def upgrade_columns(header: list[str]) -> list[str]:
    """A slabs.csv header with the Divided_slab columns (after Corner_break-M) when an older one lacks them."""
    if all(c in header for c in DIVIDED_COLUMNS) or 'Corner_break-M' not in header:
        return list(header)
    rest = [c for c in header if c not in DIVIDED_COLUMNS]
    i = rest.index('Corner_break-M') + 1
    return rest[:i] + DIVIDED_COLUMNS + rest[i:]


def bundle_rows(video_dir: Path) -> tuple[list[dict], dict[str, Path]]:
    """(rows as they go into the bundle, {image name in the bundle's slabs/: source file}). Reviewed rows are
    renumbered 0..N-1 in video order (exit frame) and their images renamed to match; unreviewed rows are kept."""
    rows = load_video_results(video_dir)
    if not (video_dir / REVIEWED_CSV).is_file():
        images = {p.name: p for p in sorted((video_dir / 'slabs').glob('*'))} if (video_dir / 'slabs').is_dir() else {}
        return rows, images
    rows = sorted(rows, key=lambda r: (_int(r.get('exit_frame')), _int(r.get('entrance_frame'))))
    images = {}
    out = []
    for i, r in enumerate(rows):
        r = dict(r, slab_id=str(i))
        src = r.get('overlay_image') or ''
        if src and (video_dir / src).is_file():
            name = f'slab_{i:04d}.jpg'
            images[name] = video_dir / src
            r['overlay_image'] = f'slabs/{name}'
        else:
            r['overlay_image'] = ''
        out.append(r)
    return out, images


def reviewed_counts(video_dir: Path, n_slabs: int) -> tuple[int, int] | None:
    """(slabs marked reviewed, slabs) for a reviewed video, else None."""
    if not (video_dir / REVIEWED_CSV).is_file():
        return None
    try:
        slabs = json.loads((video_dir / REVIEW_STATUS).read_text()).get('slabs', {})
    except (OSError, ValueError):
        slabs = {}
    return sum(1 for v in slabs.values() if isinstance(v, dict) and v.get('status') == 'reviewed'), n_slabs


def _float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int(v) -> int:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def video_track(video_dir: Path, rows: list[dict], images: dict[str, Path] | None = None) -> VideoTrack:
    """Map points for one video: slabs with exit GPS; image path relative to the project folder if it exists
    (in the video folder, or with `images`, among the bundle's images)."""
    slabs = []
    for r in rows:
        lat, lon = _float(r.get('exit_lat')), _float(r.get('exit_lon'))
        if lat is None or lon is None:
            continue
        img = r.get('overlay_image') or ''
        found = (Path(img).name in images) if images is not None else (video_dir / img).is_file()
        image = f"{video_dir.name}/{img}" if img and found else None
        slabs.append(SlabPoint(video=video_dir.name, slab_id=_int(r.get('slab_id')),
                               exit_time_s=_float(r.get('exit_time_s')) or 0.0, lat=lat, lon=lon,
                               counts={c: _int(r.get(c)) for c in SLAB_COLUMNS}, image=image))
    return VideoTrack(name=video_dir.name, slabs=slabs)


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


README = """\
{project}: PCC slab distress results
{underline}

What's here
-----------
  {project}.kml          Google Earth map (open in Google Earth Pro; keep this folder together)
{kmz_line}  all_slabs.csv         every slab of every video, one row per slab
  <video>/slabs.csv     the same rows for one video
  <video>/slabs/        one image per slab: the video frame with the detected joints and distresses drawn on it

Opening the map
---------------
  Google Earth Pro: File > Open > {project}.kml. Images load from the folders next to it, so move or zip
  the whole folder, not just the .kml.
{kmz_open}
Zoom levels
-----------
  Zoomed out:   a star for each video
  City zoom:    a line along each video's route
  Street zoom:  an icon for each slab; click it for the slab's distress counts and image

  Slab icon colour = the most severe distress on the slab:
  green = none, yellow = low (L), orange = medium (M), red = high (H).

CSV columns
-----------
  video, slab_id                        source video and slab number (counts up through the video)
  entrance_frame, exit_frame            frame numbers in the video when the slab is first and last seen
  entrance_time_s, exit_time_s          the same in seconds from the start of the video
  entry_lat, entry_lon,                 GPS position at those times (blank if the video had no GPS);
  exit_lat, exit_lon                    the map places each slab at its exit position
  Corner_break-L/M/H, Linear_cracking-L/M/H, Patch-L/M/H, Piece, Scaling-L/M/H, Spalling-L/M/H
                                        number of each distress and severity on the slab
  Divided_slab-L/M/H                    1 if the slab is divided (4 or more pieces): the severity from the
                                        number of pieces and the severity of most of its cracks (MTC manual).
                                        A Divided_slab-M or -H slab is a shattered slab: no other distress is
                                        counted for it (all other columns 0; Piece is kept)
  overlay_image                         the slab's image: in all_slabs.csv relative to this folder,
                                        in <video>/slabs.csv relative to that video's folder
"""


def _write_readme(dest: Path, project: str, kmz: bool) -> None:
    kmz_line = f"  {project}.kmz          the same map with the images packed in (one file; smaller images)\n" if kmz else ''
    kmz_open = (f"  Google Earth Web or Pro: open {project}.kmz. It contains everything and can be shared as one file.\n"
                if kmz else '')
    (dest / 'README.txt').write_text(README.format(project=project, underline='=' * (len(project) + 37),
                                                   kmz_line=kmz_line, kmz_open=kmz_open), encoding='utf-8')


def _check_paths(project: str, output_root: Path, deliverables_root: Path) -> tuple[str, Path, Path]:
    """Project must be a plain folder name; source and destination must not overlap (--force deletes dest)."""
    project = project.rstrip('/\\')
    if project in ('', '.', '..') or Path(project).name != project:
        raise DeliverablesError(f"project must be a folder name under the output root, not a path: {project!r}")
    src, dest = Path(output_root) / project, Path(deliverables_root) / project
    rs, rd = src.resolve(), dest.resolve()
    if rs == rd or rs in rd.parents or rd in rs.parents:
        raise DeliverablesError(f"destination {dest} overlaps the results folder {src}; use another --deliverables-root")
    return project, src, dest


def _check_headers(finished: list[Path]) -> None:
    """All slabs.csv files must have the same columns (all_slabs.csv merges them); checked before writing."""
    first = None
    for d in finished:
        with open(d / 'slabs.csv', newline='', encoding='utf-8') as f:
            header = upgrade_columns(next(csv.reader(f), None) or [])
        if first is None:
            first = (d, header)
        elif header != first[1]:
            raise DeliverablesError(f"{d.name}/slabs.csv has different columns from {first[0].name}/slabs.csv "
                                    "(results from different pcc_core versions?); re-run or remove one")


def _count_features(kml_text: str) -> dict[str, int]:
    return {'stars': kml_text.count('<styleUrl>#star</styleUrl>'),
            'lines': kml_text.count('<styleUrl>#line</styleUrl>'),
            'slab_icons': kml_text.count('<styleUrl>#slab-')}


def build_deliverables(project: str, *, output_root: Path = Path('output'), deliverables_root: Path = Path('deliverables'),
                       kmz: bool = False, include_labels: bool = False, force: bool = False, dry_run: bool = False,
                       line_px: int = 256, slab_px: int = 2048) -> Summary:
    project, src, dest = _check_paths(project, output_root, deliverables_root)
    if not src.is_dir():
        raise DeliverablesError(f"project folder not found: {src}")
    summary = Summary(dest=dest)
    finished = []
    for d in sorted((p for p in src.iterdir() if p.is_dir()), key=lambda p: p.name):
        (finished if (d / 'slabs.csv').is_file() else summary.skipped).append(d)
    summary.skipped = [d.name for d in summary.skipped]
    if not finished:
        raise DeliverablesError(f"no finished videos (with slabs.csv) in {src}")
    if dest.exists() and not force and not dry_run:
        raise DeliverablesError(f"destination exists: {dest} (use --force to replace it)")
    _check_headers(finished)

    tracks = []
    planned = 0
    bundles = {}
    for d in finished:
        rows, images = bundle_rows(d)
        bundles[d.name] = (rows, images)
        summary.videos.append(d.name)
        summary.slabs += len(rows)
        summary.missing_images += sum(1 for r in rows if not (r.get('overlay_image')
                                                              and Path(r['overlay_image']).name in images))
        rv = reviewed_counts(d, len(rows))
        if rv is not None:
            summary.reviewed[d.name] = rv
        track = video_track(d, rows, images)
        if rows and not track.slabs:
            summary.no_gps.append(d.name)
        tracks.append(track)
        planned += (d / 'slabs.csv').stat().st_size + sum(p.stat().st_size for p in images.values())
        if include_labels and (d / 'labels').is_dir():
            planned += _dir_bytes(d / 'labels')
    lod = dict(line_px=line_px, slab_px=slab_px)
    kml_text = build_kml(project, tracks, **lod)
    summary.map_features = _count_features(kml_text)
    if dry_run:
        summary.bundle_bytes = planned
        return summary

    # Build beside the destination, then swap it in: a failure never leaves a half-built bundle
    # or destroys the previous delivery.
    tmp = dest.parent / f".{project}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        for d in finished:
            out = tmp / d.name
            out.mkdir()
            rows, images = bundles[d.name]
            _write_rows(out / 'slabs.csv', rows, _csv_columns(d))
            if images:
                (out / 'slabs').mkdir()
                for name, src_img in images.items():
                    shutil.copy2(src_img, out / 'slabs' / name)
            if include_labels and (d / 'labels').is_dir():
                shutil.copytree(d / 'labels', out / 'labels')
        merge_csvs([tmp / name / 'slabs.csv' for name in summary.videos], tmp / 'all_slabs.csv')
        _write_readme(tmp, project, kmz)
        (tmp / f"{project}.kml").write_text(kml_text, encoding='utf-8')
        summary.bad_hrefs = verify_kml_image_hrefs(kml_text, tmp)
        if kmz:
            summary.kmz_bytes = write_kmz(tmp / f"{project}.kmz", project, tracks, tmp, **lod)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    if dest.exists():
        shutil.rmtree(dest)
    tmp.rename(dest)
    summary.kml = dest / f"{project}.kml"
    summary.kmz = dest / f"{project}.kmz" if kmz else None
    summary.bundle_bytes = _dir_bytes(dest)
    return summary


def _csv_columns(video_dir: Path) -> list[str]:
    with open(video_dir / 'slabs.csv', newline='', encoding='utf-8') as f:
        return upgrade_columns(next(csv.reader(f)))


def _write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='generate-pcc-deliverables', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('-p', '--project', required=True, help='project folder name under --output-root')
    p.add_argument('--output-root', type=Path, default=Path('output'), help='where pcc_core wrote results (default: output)')
    p.add_argument('--deliverables-root', type=Path, default=Path('deliverables'), help='default: deliverables')
    p.add_argument('--kmz', action='store_true', help='also write <project>.kmz with 960 px images packed in')
    p.add_argument('--include-labels', action='store_true', help="copy each video's labels/ (large; for the review app)")
    p.add_argument('--force', action='store_true', help='replace an existing deliverables/<project>/')
    p.add_argument('-n', '--dry-run', action='store_true', help='show what would be delivered, write nothing')
    p.add_argument('--lod-line-px', type=int, default=256, help='switch star -> line at this region size in pixels')
    p.add_argument('--lod-slab-px', type=int, default=2048, help='switch line -> slab icons at this region size in pixels')
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        s = build_deliverables(a.project, output_root=a.output_root, deliverables_root=a.deliverables_root,
                               kmz=a.kmz, include_labels=a.include_labels, force=a.force, dry_run=a.dry_run,
                               line_px=a.lod_line_px, slab_px=a.lod_slab_px)
    except DeliverablesError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{'Would deliver' if a.dry_run else 'Delivered'} {len(s.videos)} video(s), {s.slabs} slabs -> {s.dest}")
    for name in s.skipped:
        print(f"  skipped {name}: no slabs.csv (failed or unfinished)")
    for name, (done, total) in s.reviewed.items():
        print(f"  reviewed {name}: {done}/{total} slabs")
    for name in s.no_gps:
        print(f"  warning: {name} has no GPS; it is not on the map")
    if s.missing_images:
        print(f"  warning: {s.missing_images} slab image(s) missing")
    if a.dry_run:
        print(f"  size about {_mb(s.bundle_bytes)} (before map files)")
        return 0
    print(f"  map: {s.kml} ({s.map_features['stars']} stars, {s.map_features['lines']} lines, "
          f"{s.map_features['slab_icons']} slab icons)")
    if s.kmz:
        print(f"  kmz: {s.kmz} ({_mb(s.kmz_bytes)})")
    print(f"  total size: {_mb(s.bundle_bytes)}")
    if s.bad_hrefs:
        print(f"error: {len(s.bad_hrefs)} image link(s) in the map don't resolve, e.g. {s.bad_hrefs[0]}", file=sys.stderr)
        return 1
    return 0
