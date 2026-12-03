"""Mutation check: inject known errors into abel_inversion IN MEMORY and confirm tests fail.

Not collected by pytest (no test_ prefix). Run: ../.venv/bin/python -I tests/mutation_check.py
Source files are never modified. Real-data tests bind functions at import, so only the synthetic
tests exercise these mutants."""
import sys, io, contextlib
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
import pytest
import abel_inversion as ai
orig_lnn, orig_check, orig_geo = ai._lnn_at, ai._check_inputs, ai.refractive_to_geometric_height

def skip_first_segment(hx, h, alpha, R):          # singular segment dropped
    k = np.searchsorted(h, hx, side="right")
    if k >= h.size: return 0.0
    return orig_lnn(h[k], h, alpha, R) if k < h.size else 0.0
def no_pi(hx, h, alpha, R): return orig_lnn(hx, h, alpha, R) * np.pi
def clip_negative(h, a, R):
    h, a = orig_check(h, a, R); return h, np.clip(a, 0, None)
def geo_wrong(h_x, ln_n, R): return np.asarray(h_x, float)

MUTANTS = {"skip singular first segment": ("_lnn_at", skip_first_segment),
           "missing 1/pi": ("_lnn_at", no_pi),
           "clip alpha<0": ("_check_inputs", clip_negative),
           "z = x - R (no 1/n)": ("refractive_to_geometric_height", geo_wrong)}
for name, (attr, fn) in MUTANTS.items():
    setattr(ai, attr, fn)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = pytest.main(["-q", "-p", "no:cacheprovider", "tests/test_abel_inversion.py", "tests/test_geometry.py"])
    fails = [l.split("::")[1].split(" ")[0] for l in buf.getvalue().splitlines() if l.startswith("FAILED")]
    print(f"MUTANT {name!r}: exit={rc}, {len(fails)} failed: {sorted(set(fails))}")
    ai._lnn_at, ai._check_inputs, ai.refractive_to_geometric_height = orig_lnn, orig_check, orig_geo
