"""
Demonstrate inextensible template-based surface reconstruction.

Python port of demo_inextensibleReconstruction.m from TB-Mo-DR-MD v1.0b.
"""

import sys
from pathlib import Path

from utils.loader import _load_real_scene
from demo_inextensibleReconstruction import demo_inextensibleReconstruction

def main() -> None:
    scene = _load_real_scene()
    demo_inextensibleReconstruction(scene=scene)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()

