"""Pack the minimal RadioMapSeer DPM subset (~744 MB) into a single uncompressed .tar for Colab H100.

Includes ONLY the exact directories required for DPM training & evaluation:
  - png/buildings_complete (701 files, ~1.7 MB)
  - png/antennas (56,080 files, ~9.0 MB)
  - gain/DPM (56,080 files, ~733.1 MB)

Uncompressed tar makes both local creation (~10s) and Colab /content/ extraction (~5s) nearly instantaneous.
"""

from __future__ import annotations

import hashlib
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT / "RadioMapSeer"
OUT_TAR = Path(__file__).resolve().parent / "radiomapseer_dpm.tar"
OUT_SHA = Path(__file__).resolve().parent / "radiomapseer_dpm.tar.sha256"

INCLUDE_DIRS = (
    "png/buildings_complete",
    "png/antennas",
    "gain/DPM",
)


def main() -> None:
    if OUT_TAR.is_file() and OUT_SHA.is_file() and OUT_TAR.stat().st_size > 700 * 1024 * 1024:
        print(f"SKIP: {OUT_TAR} already exists ({OUT_TAR.stat().st_size / (1024*1024):.1f} MB) with SHA file.")
        return
    t0 = time.time()
    files = []
    for rel in INCLUDE_DIRS:
        d = DATA_ROOT / rel
        if not d.is_dir():
            raise FileNotFoundError(f"Missing directory: {d}")
        dir_files = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        print(f"Found {len(dir_files):6d} PNGs in {rel}")
        files.extend((p, f"RadioMapSeer/{rel}/{p.name}") for p in dir_files)

    print(f"Writing {len(files):,} files to {OUT_TAR} ...")
    with tarfile.open(str(OUT_TAR), mode="w") as tf:
        for src, arcname in files:
            tf.add(str(src), arcname=arcname, recursive=False)

    size_mb = OUT_TAR.stat().st_size / (1024 * 1024)
    digest = hashlib.sha256()
    with OUT_TAR.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    OUT_SHA.write_text(f"{sha}  {OUT_TAR.name}\n", encoding="utf-8")
    print(f"DONE in {time.time() - t0:.1f}s | Size: {size_mb:.1f} MB | SHA-256: {sha}")


if __name__ == "__main__":
    main()
