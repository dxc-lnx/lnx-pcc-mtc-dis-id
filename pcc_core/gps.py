"""GPS track extraction from GoPro videos (GPMF via exiftool) and time interpolation.

GoPro stores GPS in ~1 s blocks ("DocN") of ~10 samples each ("DocN", "DocN-1", ... "DocN-9").
Each sample is timed at SampleTime(N) + k * SampleDuration(N) / samples_in_block(N).
(The older kml.fmt route kept only one point per block and dropped real timing.)
"""
from __future__ import annotations

import bisect
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

_KEY_RE = re.compile(r'^Doc(\d+)(?:-(\d+))?:(SampleTime|SampleDuration|GPSLatitude|GPSLongitude)$')


@dataclass
class GpsTrack:
    times: list[float]   # seconds from video start, ascending
    lats: list[float]
    lons: list[float]
    source: str          # file the track was read from

    def __len__(self) -> int:
        return len(self.times)

    def at(self, t_sec: float) -> tuple[float, float] | None:
        """(lat, lon) linearly interpolated at t_sec, clamped to the track ends."""
        n = len(self.times)
        if n == 0:
            return None
        if n == 1 or t_sec <= self.times[0]:
            return self.lats[0], self.lons[0]
        if t_sec >= self.times[-1]:
            return self.lats[-1], self.lons[-1]
        j = bisect.bisect_right(self.times, t_sec) - 1
        t0, t1 = self.times[j], self.times[j + 1]
        a = 0.0 if t1 == t0 else (t_sec - t0) / (t1 - t0)
        lat = (1 - a) * self.lats[j] + a * self.lats[j + 1]
        lon = (1 - a) * self.lons[j] + a * self.lons[j + 1]
        return lat, lon


def parse_exiftool_json(record: dict, source: str = '') -> GpsTrack:
    """Build a GpsTrack from one exiftool `-ee3 -n -j -G3` record."""
    blocks: dict[int, dict] = {}
    for key, value in record.items():
        m = _KEY_RE.match(key)
        if not m:
            continue
        doc, sub, tag = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        b = blocks.setdefault(doc, {'samples': {}})
        if tag in ('SampleTime', 'SampleDuration'):
            b[tag] = float(value)
        else:
            b['samples'].setdefault(sub, {})[tag] = float(value)

    points: list[tuple[float, float, float]] = []
    docs = sorted(blocks)
    for i, doc in enumerate(docs):
        b = blocks[doc]
        samples = {k: s for k, s in b['samples'].items() if 'GPSLatitude' in s and 'GPSLongitude' in s}
        if not samples:
            continue
        start = b.get('SampleTime', float(doc - 1))
        dur = b.get('SampleDuration')
        if dur is None:
            nxt = blocks.get(docs[i + 1]) if i + 1 < len(docs) else None
            dur = (nxt.get('SampleTime', start + 1.0) - start) if nxt else 1.0
        n = len(samples)
        for rank, k in enumerate(sorted(samples)):
            s = samples[k]
            points.append((start + rank * dur / n, s['GPSLatitude'], s['GPSLongitude']))

    points.sort(key=lambda p: p[0])
    # drop exact (0, 0) fixes, which GoPro writes before a satellite lock
    points = [p for p in points if not (p[1] == 0.0 and p[2] == 0.0)]
    return GpsTrack([p[0] for p in points], [p[1] for p in points], [p[2] for p in points], source)


def read_track(video: Path) -> GpsTrack:
    """Read the embedded GPS track of one video with exiftool."""
    if shutil.which('exiftool') is None:
        raise RuntimeError("exiftool not found on PATH")
    cmd = ['exiftool', '-ee3', '-n', '-j', '-G3',
           '-SampleTime', '-SampleDuration', '-GPSLatitude', '-GPSLongitude', str(video)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        log.warning("exiftool failed on %s: %s", video, res.stderr.strip()[:300])
        return GpsTrack([], [], [], str(video))
    record = json.loads(res.stdout)[0]
    return parse_exiftool_json(record, source=str(video))


def _original_for_cropped(video: Path) -> Path | None:
    """For '<name>_cropped.<ext>', find '<name>.<any ext case>' next to it."""
    stem = video.stem
    if not stem.lower().endswith('_cropped'):
        return None
    base = stem[: -len('_cropped')]
    for cand in video.parent.iterdir():
        if cand != video and cand.stem == base and cand.suffix.lower() in ('.mp4', '.mov', '.mkv', '.avi'):
            return cand
    return None


def load_track(video: str | Path, gps_source: str | Path | None = None) -> GpsTrack:
    """GPS track for a video.

    Order: explicit gps_source; the video itself; for '*_cropped' videos without a track
    (cropping strips the GPMF stream), the same-named original next to it.
    Returns an empty track if nothing usable is found.
    """
    video = Path(video)
    if gps_source:
        return read_track(Path(gps_source))
    track = read_track(video)
    if len(track) >= 2:
        return track
    original = _original_for_cropped(video)
    if original is not None:
        alt = read_track(original)
        if len(alt) >= 2:
            log.info("GPS: %s has no track; using %s", video.name, original.name)
            return alt
    log.warning("GPS: no usable track for %s; lat/lon columns will be empty", video.name)
    return track
