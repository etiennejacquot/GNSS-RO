"""Reproducible, size-bounded acquisition of a small COSMIC-2 atmPrf sample.

Why this design
---------------
CDAAC publishes COSMIC-2 atmPrf profiles only as one daily tar.gz per day
(e.g. atmPrf_nrt_2024_001.tar.gz, 1 661 126 447 bytes; verified by HTTP HEAD on 2026-11-16).
The server advertises `Accept-Ranges: bytes`, so we download only the first N bytes of the
archive. A gzip stream can be decompressed from its start, so every tar member that lies
completely inside that prefix can be recovered intact. The byte range is a hard upper bound
on the download size.

Safety: archive content is treated as untrusted bytes. Members are never extracted with
their own paths; only regular files whose basename matches the documented atmPrf pattern are
written, under a fixed output directory, and only if the full member size was read.

Usage
-----
  ../.venv/bin/python -I src/download_data.py fetch   --nbytes 1048576  --out data/raw/_staging/x.part
  ../.venv/bin/python -I src/download_data.py list    data/raw/_staging/x.part
  ../.venv/bin/python -I src/download_data.py extract data/raw/_staging/x.part --outdir data/raw/<dir>

Other archives (defaults unchanged): ``fetch --url`` and ``extract --url --member-re`` let the
same size-capped method be used for another CDAAC daily archive (the bfrPrf probe). The member regex must be
written only after the real member names have been listed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import zlib
from pathlib import Path

ARCHIVE_URL = (
    "https://data.cosmic.ucar.edu/gnss-ro/cosmic2/nrt/level2/2024/001/"
    "atmPrf_nrt_2024_001.tar.gz"
)
ARCHIVE_SIZE_BYTES = 1_661_126_447  # from HTTP HEAD, 2026-11-16
MAX_PREFIX_BYTES = 50 * 1024 * 1024  # refuse anything above 50 MiB (keep downloads small)

# Documented template: atmPrf_IIII.YYYY.DDD.HH.MM.GGG_SSSS.VVVV_nc (CDAAC format page)
MEMBER_RE = re.compile(r"^atmPrf_[A-Za-z0-9]+\.\d{4}\.\d{3}\.\d{2}\.\d{2}\.[A-Z]\d{2}_\d{4}\.\d{4}_nc$")


def fetch(nbytes: int, out: Path, url: str = ARCHIVE_URL) -> None:
    """Download bytes [0, nbytes-1] of `url` with curl; verify the byte count."""
    if not 0 < nbytes <= MAX_PREFIX_BYTES:
        raise SystemExit(f"nbytes must be in (0, {MAX_PREFIX_BYTES}]")
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl", "-sS", "--fail", "-r", f"0-{nbytes - 1}", "-o", str(out), url]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    got = out.stat().st_size
    if got != nbytes:
        raise SystemExit(f"expected {nbytes} bytes, got {got} (server may have ignored Range)")
    print(f"ok: {got} bytes -> {out}")


def iter_complete_members(prefix: Path):
    """Yield (TarInfo, bytes) for every member fully contained in a truncated tar.gz prefix."""
    with prefix.open("rb") as fh:
        tf = tarfile.open(fileobj=fh, mode="r|gz")
        try:
            for m in tf:
                if not m.isfile():
                    yield m, None
                    continue
                f = tf.extractfile(m)
                data = f.read() if f is not None else b""
                if len(data) != m.size:
                    return  # truncated member: stop
                yield m, data
        except (EOFError, tarfile.ReadError, zlib.error, OSError):
            return  # end of the downloaded prefix


def list_members(prefix: Path) -> list[dict]:
    rows = []
    for m, data in iter_complete_members(prefix):
        rows.append({"name": m.name, "size": m.size, "type": "file" if m.isfile() else "other"})
    for r in rows:
        print(f"{r['size']:>10d}  {r['type']:5s}  {r['name']}")
    files = [r for r in rows if r["type"] == "file"]
    if files:
        sizes = [r["size"] for r in files]
        print(f"\n{len(files)} complete files, mean size {sum(sizes) / len(sizes) / 1024:.1f} KiB "
              f"(uncompressed), {len(rows) - len(files)} non-file entries")
    return rows


def extract(prefix: Path, outdir: Path, member_re: re.Pattern = MEMBER_RE, url: str = ARCHIVE_URL,
            archive_size: int | None = ARCHIVE_SIZE_BYTES) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    skipped = []
    for m, data in iter_complete_members(prefix):
        base = Path(m.name).name
        if data is None or not member_re.match(base):
            skipped.append(m.name)
            continue
        target = outdir / base
        if target.exists():
            raise SystemExit(f"refusing to overwrite existing raw file {target}")
        target.write_bytes(data)
        manifest.append({"file": base, "member": m.name, "bytes": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()})
    meta = {"source_url": url, "archive_size_bytes": archive_size,
            "prefix_file": prefix.name, "prefix_bytes": prefix.stat().st_size,
            "n_files": len(manifest), "skipped_members": skipped, "files": manifest}
    (outdir / "MANIFEST.json").write_text(json.dumps(meta, indent=1))
    print(f"extracted {len(manifest)} files to {outdir}; skipped {len(skipped)}: {skipped[:5]}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--nbytes", type=int, required=True); f.add_argument("--out", type=Path, required=True)
    f.add_argument("--url", default=ARCHIVE_URL)
    l = sub.add_parser("list"); l.add_argument("prefix", type=Path)
    e = sub.add_parser("extract"); e.add_argument("prefix", type=Path); e.add_argument("--outdir", type=Path, required=True)
    e.add_argument("--url", default=ARCHIVE_URL, help="source URL recorded in MANIFEST.json")
    e.add_argument("--member-re", default=None, help="regex for member basenames (default: atmPrf pattern)")
    e.add_argument("--archive-size", type=int, default=None, help="archive size from HTTP HEAD (manifest only)")
    a = p.parse_args(argv)
    if a.cmd == "fetch":
        fetch(a.nbytes, a.out, a.url)
    elif a.cmd == "list":
        list_members(a.prefix)
    elif a.member_re is None and a.url == ARCHIVE_URL:
        extract(a.prefix, a.outdir)
    else:
        if a.member_re is None:
            raise SystemExit("--member-re is required with a non-default --url")
        extract(a.prefix, a.outdir, re.compile(a.member_re), a.url, a.archive_size)


if __name__ == "__main__":
    main(sys.argv[1:])
