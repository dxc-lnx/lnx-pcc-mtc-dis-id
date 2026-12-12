"""
Copy a minimal client bundle for a site: site KML plus latest Results* overlay JPEGs only.
Run util/build_results_kml.py first to build the KML.
Preserves the same relative tree as under outputimages/<Site>/ so KML balloon <img src>
paths keep working without rewriting the KML.

Usage::

    python -m util.build_project_deliverables --site Alameda2025-11-02

    python -m util.build_project_deliverables --site Alameda2025-11-02 --dry-run

    python -m util.build_project_deliverables --site Alameda2025-11-02 --force

See also: ``util.build_results_kml`` (build/regenerate the KML before packaging).
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

from util.site_results_layout import iter_overlay_jpegs, pick_latest_results_dir

_IMG_SRC_RE = re.compile(
    r"""<img\s+[^>]*?src\s*=\s*(['"])(?P<href>[^'"]+)\1""",
    re.IGNORECASE | re.DOTALL,
)


def _should_skip_site_child(name: str) -> bool:
    return name.startswith(".")


def verify_kml_image_hrefs(kml_path: Path, bundle_root: Path) -> list[str]:
    """Return list of img hrefs in *kml_path* that do not exist under *bundle_root*."""
    text = kml_path.read_text(encoding="utf-8", errors="replace")
    missing: list[str] = []
    for m in _IMG_SRC_RE.finditer(text):
        href = m.group("href").strip()
        if not href or href.startswith(("http://", "https://", "file:")):
            continue
        target = (bundle_root / href).resolve()
        try:
            target.relative_to(bundle_root.resolve())
        except ValueError:
            missing.append(f"{href} (escapes bundle)")
            continue
        if not target.is_file():
            missing.append(href)
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copy site KML and latest Results* overlay JPEGs to deliverables/<Site>/."
    )
    parser.add_argument(
        "--site",
        type=str,
        required=True,
        help="Site folder name (e.g. Alameda2025-11-02).",
    )
    parser.add_argument(
        "--source-parent",
        type=Path,
        default=Path("outputimages"),
        help="Parent of the site folder (default: outputimages).",
    )
    parser.add_argument(
        "--deliverables-parent",
        type=Path,
        default=Path("deliverables"),
        help="Parent for deliverables/<site>/ (default: deliverables).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned copies; do not write files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Remove existing deliverables/<site>/ before copying.",
    )
    parser.add_argument(
        "--include-all-jpeg",
        action="store_true",
        help="Include every .jpg/.jpeg in Results root, not only names containing 'res'.",
    )
    parser.add_argument(
        "--check-kml-hrefs",
        action="store_true",
        help="After copy, verify every local <img src> in the KML exists under the bundle.",
    )
    args = parser.parse_args(argv)

    source_site = (args.source_parent / args.site).resolve()
    dest_site = (args.deliverables_parent / args.site).resolve()
    kml_name = f"{args.site}.kml"
    source_kml = source_site / kml_name

    if not source_site.is_dir():
        print(f"Source site folder not found: {source_site}", file=sys.stderr)
        return 1
    if not source_kml.is_file():
        print(f"Missing KML (build it first): {source_kml}", file=sys.stderr)
        return 1

    if dest_site.exists():
        if not args.force:
            print(
                f"Destination exists: {dest_site}\nUse --force to replace.",
                file=sys.stderr,
            )
            return 1
        if not args.dry_run:
            shutil.rmtree(dest_site)

    plan: list[tuple[Path, Path]] = []
    plan.append((source_kml, dest_site / kml_name))

    skipped_videos: list[str] = []
    for child in sorted(source_site.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if _should_skip_site_child(child.name):
            continue
        results_dir = pick_latest_results_dir(child)
        if results_dir is None:
            skipped_videos.append(f"No Results* under {child.name}")
            continue
        for img in iter_overlay_jpegs(
            results_dir, require_res_in_name=not args.include_all_jpeg
        ):
            rel = img.relative_to(source_site)
            plan.append((img, dest_site / rel))

    print(f"Site: {source_site}", file=sys.stderr)
    print(f"Destination: {dest_site}", file=sys.stderr)
    print(f"Files to copy: {len(plan)}", file=sys.stderr)
    for msg in skipped_videos:
        print(msg, file=sys.stderr)

    if args.dry_run:
        for src, dst in plan:
            print(f"  {src} -> {dst}")
        return 0

    dest_site.mkdir(parents=True, exist_ok=True)
    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    print(f"Wrote bundle: {dest_site}", file=sys.stderr)

    if args.check_kml_hrefs:
        missing = verify_kml_image_hrefs(dest_site / kml_name, dest_site)
        if missing:
            print("KML href check failed; missing or invalid paths:", file=sys.stderr)
            for m in missing:
                print(f"  {m}", file=sys.stderr)
            return 1
        print("KML local image hrefs OK.", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
