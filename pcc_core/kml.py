"""Google Earth map of a project's slabs: KML text and a KMZ with downsized images.

Each video appears at three zoom levels, switched by KML Regions (long routes are split into
~250 m pieces, each with its own 1 km region, so slab icons show along the whole route):
  zoomed out   -> a star
  city zoom    -> a line along the video's slabs
  street zoom  -> one icon per slab, coloured by its worst severity; click for the overlay image
"""
from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote
from xml.sax.saxutils import escape

from .config import DISTRESS_COLUMNS

KML_NS = 'http://www.opengis.net/kml/2.2'
STAR_ICON = 'http://maps.google.com/mapfiles/kml/shapes/star.png'
SLAB_ICON = 'http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png'
SEVERITY_COLORS = {'none': 'ff00ff00', 'L': 'ff00ffff', 'M': 'ff0080ff', 'H': 'ff0000ff'}   # KML aabbggrr
LINE_COLOR = 'ffffaa00'
LINE_WIDTH = 4
_SEVERITY_ORDER = ('none', 'L', 'M', 'H')
_M_PER_DEG_LAT = 111320.0


@dataclass
class SlabPoint:
    video: str
    slab_id: int
    exit_time_s: float
    lat: float
    lon: float
    counts: dict[str, int] = field(default_factory=dict)
    image: str | None = None          # POSIX path relative to the bundle root


@dataclass
class VideoTrack:
    name: str
    slabs: list[SlabPoint]            # only slabs with GPS


def worst_severity(counts: dict[str, int]) -> str:
    """Highest severity (L < M < H) with a non-zero count; 'none' if none. Piece has no severity."""
    worst = 'none'
    for col in DISTRESS_COLUMNS:
        sev = col.rsplit('-', 1)[-1]
        if sev in ('L', 'M', 'H') and counts.get(col, 0) > 0 and \
                _SEVERITY_ORDER.index(sev) > _SEVERITY_ORDER.index(worst):
            worst = sev
    return worst


def _coord(s: SlabPoint) -> str:
    return f"{s.lon},{s.lat},0"


def _region(center: SlabPoint, region_m: float, min_px: int, max_px: int, indent: str) -> list[str]:
    dlat = region_m / 2 / _M_PER_DEG_LAT
    dlon = region_m / 2 / (_M_PER_DEG_LAT * max(math.cos(math.radians(center.lat)), 1e-6))
    return [
        f"{indent}<Region>",
        f"{indent}  <LatLonAltBox><north>{center.lat + dlat:.7f}</north><south>{center.lat - dlat:.7f}</south>"
        f"<east>{center.lon + dlon:.7f}</east><west>{center.lon - dlon:.7f}</west></LatLonAltBox>",
        f"{indent}  <Lod><minLodPixels>{min_px}</minLodPixels><maxLodPixels>{max_px}</maxLodPixels></Lod>",
        f"{indent}</Region>",
    ]


def _dist_m(a: SlabPoint, b: SlabPoint) -> float:
    dy = (a.lat - b.lat) * _M_PER_DEG_LAT
    dx = (a.lon - b.lon) * _M_PER_DEG_LAT * math.cos(math.radians((a.lat + b.lat) / 2))
    return math.hypot(dx, dy)


def _pieces(pts: list[SlabPoint], radius_m: float) -> list[list[SlabPoint]]:
    """Split a route (in driving order) so every point of a piece is within radius_m of the piece's first point.
    The piece then spans at most 2*radius_m, so a region_m box centred on it (radius_m = region_m/4) holds it whole."""
    pieces: list[list[SlabPoint]] = []
    for s in pts:
        if pieces and _dist_m(pieces[-1][0], s) <= radius_m:
            pieces[-1].append(s)
        else:
            pieces.append([s])
    return pieces


def _box_center(piece: list[SlabPoint]) -> SlabPoint:
    lats, lons = [s.lat for s in piece], [s.lon for s in piece]
    return SlabPoint('', -1, 0.0, (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2)


def _description(s: SlabPoint, href: str | None) -> str:
    rows = ''.join(f"<tr><td>{escape(k)}</td><td align='right'>{v}</td></tr>"
                   for k in DISTRESS_COLUMNS if (v := s.counts.get(k, 0)) > 0)
    html = [f"<b>{escape(s.video)}</b> &middot; slab {s.slab_id} &middot; t = {s.exit_time_s:.1f} s<br>",
            f"<table border='1' cellpadding='3' style='border-collapse:collapse'>{rows}</table>" if rows
            else "<i>no distresses</i>"]
    if href is not None:
        html.append(f"<br><img src='{quote(href)}' style='max-width:960px'>")
    return ''.join(html).replace(']]>', ']]&gt;')


def _styles() -> list[str]:
    out = [f'    <Style id="star"><IconStyle><scale>1.3</scale><Icon><href>{STAR_ICON}</href></Icon></IconStyle></Style>',
           f'    <Style id="line"><LineStyle><color>{LINE_COLOR}</color><width>{LINE_WIDTH}</width></LineStyle></Style>']
    for sev, color in SEVERITY_COLORS.items():
        out.append(f'    <Style id="slab-{sev}"><IconStyle><color>{color}</color><scale>0.6</scale>'
                   f'<Icon><href>{SLAB_ICON}</href></Icon></IconStyle></Style>')
    return out


def build_kml(title: str, videos: list[VideoTrack], *, href: Callable[[SlabPoint], str | None] = lambda s: s.image,
              line_px: int = 256, slab_px: int = 2048, region_m: float = 1000.0) -> str:
    parts = ['<?xml version="1.0" encoding="UTF-8"?>', f'<kml xmlns="{KML_NS}">', '  <Document>',
             f'    <name>{escape(title)}</name>', '    <open>1</open>', *_styles()]
    for v in videos:
        if not v.slabs:
            continue
        pts = sorted(v.slabs, key=lambda s: s.exit_time_s)
        center = pts[len(pts) // 2]
        name = escape(v.name)
        parts += ['    <Folder>', f'      <name>{name}</name>',
                  '      <Placemark>', f'        <name>{name}</name>', '        <styleUrl>#star</styleUrl>',
                  *_region(center, region_m, 0, line_px, '        '),
                  f'        <Point><coordinates>{_coord(center)}</coordinates></Point>', '      </Placemark>']
        pieces = _pieces(pts, region_m / 4)
        prev_last = None
        for k, piece in enumerate(pieces):
            box = _box_center(piece)
            suffix = f" ({k + 1}/{len(pieces)})" if len(pieces) > 1 else ''
            line = ([prev_last] if prev_last else []) + piece     # joins the pieces into one continuous line
            if len(line) >= 2:
                parts += ['      <Placemark>', f'        <name>{name}{suffix}</name>', '        <styleUrl>#line</styleUrl>',
                          *_region(box, region_m, line_px, slab_px, '        '),
                          '        <LineString><tessellate>1</tessellate>'
                          f'<coordinates>{" ".join(_coord(s) for s in line)}</coordinates></LineString>',
                          '      </Placemark>']
            parts += ['      <Folder>', f'        <name>slabs{suffix}</name>',
                      *_region(box, region_m, slab_px, -1, '        ')]
            for s in sorted(piece, key=lambda s: s.slab_id):
                parts += ['        <Placemark>', f'          <name>Slab {s.slab_id}</name>',
                          f'          <description><![CDATA[{_description(s, href(s))}]]></description>',
                          f'          <styleUrl>#slab-{worst_severity(s.counts)}</styleUrl>',
                          f'          <Point><coordinates>{_coord(s)}</coordinates></Point>', '        </Placemark>']
            parts += ['      </Folder>']
            prev_last = piece[-1]
        parts += ['    </Folder>']
    parts += ['  </Document>', '</kml>']
    return '\n'.join(parts) + '\n'


_IMG_SRC_RE = re.compile(r"""<img\s+[^>]*?src\s*=\s*(['"])(?P<href>[^'"]+)\1""", re.IGNORECASE | re.DOTALL)


def verify_kml_image_hrefs(kml_text: str, root: Path) -> list[str]:
    """Local <img src> hrefs in kml_text that don't exist under root (or escape it)."""
    root = Path(root).resolve()
    missing = []
    for m in _IMG_SRC_RE.finditer(kml_text):
        h = unquote(m.group('href').strip())
        if not h or h.startswith(('http://', 'https://', 'file:')):
            continue
        target = (root / h).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            missing.append(h)
    return missing


def write_kmz(kmz_path: Path, title: str, videos: list[VideoTrack], bundle_root: Path, *,
              width: int = 960, quality: int = 85, **lod) -> int:
    """Self-contained KMZ: doc.kml + images/<image path> resized to `width` px. Returns the file size in bytes."""
    import cv2

    bundle_root = Path(bundle_root)
    present = {s.image for v in videos for s in v.slabs if s.image and (bundle_root / s.image).is_file()}
    doc = build_kml(title, videos, href=lambda s: f"images/{s.image}" if s.image in present else None, **lod)
    kmz_path = Path(kmz_path)
    kmz_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(kmz_path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('doc.kml', doc)                 # first entry: Google Earth reads the first .kml
        for rel in sorted(present):
            img = cv2.imread(str(bundle_root / rel))
            if img is None:
                continue
            h, w = img.shape[:2]
            if w > width:
                img = cv2.resize(img, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                z.writestr(f"images/{rel}", buf.tobytes(), compress_type=zipfile.ZIP_STORED)
    return kmz_path.stat().st_size
