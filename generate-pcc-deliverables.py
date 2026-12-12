#!/usr/bin/env python3
"""Copy a project's pcc_core results into deliverables/<project>/ for clients, with a Google Earth map.

    venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02
    venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02 --kmz --force
    venv/bin/python generate-pcc-deliverables.py -p Alameda2025-11-02 -n          # dry run
    venv/bin/python generate-pcc-deliverables.py --help

The work is done in pcc_core/deliverables.py (map: pcc_core/kml.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pcc_core.deliverables import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())
