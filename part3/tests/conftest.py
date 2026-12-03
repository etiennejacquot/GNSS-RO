"""Put the repository root on sys.path so this part can import Part 1's validated
Abel inversion as `part1.src.abel_inversion`. Never copy it."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
