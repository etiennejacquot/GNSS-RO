"""Smoke test of the shared-code contract: Part 1's Abel inversion and
forward model are imported from part1/src, not duplicated in this part."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PART = Path(__file__).resolve().parents[1]


def test_abel_inversion_is_imported_from_part1():
    from part1.src import abel_inversion as ai
    from part1.src import forward_model as fm
    assert Path(ai.__file__).resolve() == ROOT / "part1" / "src" / "abel_inversion.py"
    assert Path(fm.__file__).resolve() == ROOT / "part1" / "src" / "forward_model.py"
    for name in ("invert_profile", "abel_invert", "refractivity", "reference_radius",
                 "refractive_to_geometric_height"):
        assert callable(getattr(ai, name)), name


def test_no_local_copy_of_the_inversion():
    assert not [p for p in PART.rglob("*.py") if p.name in ("abel_inversion.py", "forward_model.py")]
