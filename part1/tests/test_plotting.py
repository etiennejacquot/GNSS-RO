"""Figure output and the float32 rounding budget used in fig10."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import plotting  # noqa: E402


def test_save_writes_pdf_and_png_and_is_reproducible(tmp_path):
    plotting.setup_style()
    paths = []
    for _ in range(2):
        fig, ax = plotting.plt.subplots()
        ax.plot([0, 1], [0, 1])
        paths.append(plotting.save(fig, "smoke", figdir=tmp_path))
    pdf, png = paths[0]
    assert pdf.suffix == ".pdf" and png.suffix == ".png"
    assert pdf.stat().st_size > 0 and png.stat().st_size > 0
    first = pdf.read_bytes()
    # Matplotlib's default CreationDate has 1 s resolution, so byte equality alone could pass by luck
    # so also require that no CreationDate is written at all.
    assert b"/CreationDate" not in first
    # second save overwrote the same files; without a CreationDate the PDF must be identical
    fig, ax = plotting.plt.subplots()
    ax.plot([0, 1], [0, 1])
    plotting.save(fig, "smoke2", figdir=tmp_path)
    assert (tmp_path / "smoke2.pdf").read_bytes() == first


def test_quantization_budget_matches_float32_spacing():
    # At 40 km: ulp(float32) = 2**-18 km = 3.815 mm for both heights; the Ref term is tiny at N ~ 1.
    b = plotting.quantization_budget_mm([40.5], [40.0], [1.0])
    expected = 0.5 * 3.814697265625 * 2 + 0.5 * float(np.spacing(np.float32(1.0))) * 1e-6 * 6411.0 * 1e6
    assert np.isclose(b[0], expected, rtol=1e-12)
    # Near the surface the Impact_height term dominates over MSL_alt: h ~ 2.3 km, z ~ 0.02 km.
    lo = plotting.quantization_budget_mm([2.3], [0.02], [357.0])
    assert 0.12 < lo[0] < 0.25  # 0.5*0.238 + 0.5*0.0019 mm + Ref term (0.5*3.05e-5*1e-6*6.37e9 mm = 0.097 mm)
