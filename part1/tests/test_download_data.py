"""The truncated-archive reader must return only members that are completely contained in the prefix."""
import gzip
import io
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import download_data as dd  # noqa: E402

NAMES = [f"atmPrf_C2E1.2024.001.00.0{i}.G1{i}_0001.0001_nc" for i in range(4)]


def _make_targz(tmp_path):
    rng = __import__("numpy").random.default_rng(0)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in NAMES:
            payload = rng.bytes(200_000)  # incompressible, so the byte prefix maps ~linearly to members
            ti = tarfile.TarInfo(name); ti.size = len(payload)
            tf.addfile(ti, io.BytesIO(payload))
    gz = gzip.compress(buf.getvalue())
    full = tmp_path / "full.tar.gz"; full.write_bytes(gz)
    return gz, full


def test_full_archive_lists_all(tmp_path):
    _, full = _make_targz(tmp_path)
    got = [m.name for m, d in dd.iter_complete_members(full)]
    assert got == NAMES


def test_prefix_returns_only_complete_members(tmp_path):
    gz, _ = _make_targz(tmp_path)
    part = tmp_path / "x.part"; part.write_bytes(gz[: int(len(gz) * 0.6)])
    got = list(dd.iter_complete_members(part))
    assert 1 <= len(got) < len(NAMES)
    assert all(len(d) == m.size == 200_000 for m, d in got)
    assert [m.name for m, _ in got] == NAMES[: len(got)]


def test_extract_writes_manifest_and_refuses_overwrite(tmp_path):
    gz, _ = _make_targz(tmp_path)
    part = tmp_path / "x.part"; part.write_bytes(gz[: int(len(gz) * 0.6)])
    out = tmp_path / "raw"
    dd.extract(part, out)
    assert (out / "MANIFEST.json").exists()
    import pytest
    with pytest.raises(SystemExit):
        dd.extract(part, out)


def test_member_name_pattern():
    assert dd.MEMBER_RE.match("atmPrf_C2E1.2024.001.00.01.R05_0001.0001_nc")
    assert not dd.MEMBER_RE.match("../../etc/atmPrf_x")
