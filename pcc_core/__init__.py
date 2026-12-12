"""PCC distress processing: survey video -> per-slab MTC distress counts (CSV)."""
from .config import DISTRESS_COLUMNS, PipelineConfig, load_config

__all__ = ['DISTRESS_COLUMNS', 'PipelineConfig', 'load_config', 'process_video']


def process_video(*args, **kwargs):
    from .pipeline import process_video as _pv
    return _pv(*args, **kwargs)
