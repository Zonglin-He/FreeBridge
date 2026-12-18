"""Fetch six fields of BBBC021 for a small, field-split integration check."""

import csv
import io
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://data.broadinstitute.org/bbbc/BBBC021/BBBC021_v1_"
PLATE = "Week1_22123"
SIZE = 839436312
ROOT = Path("data/bbbc021")
CHANNELS = ["Actin", "Tubulin", "DAPI"]


def fetch(name, byte_range=None):
    args = ["curl", "-fsSL", "--max-time", "100", "--retry", "2"]
    if byte_range:
        args.extend(["--range", byte_range])
    return subprocess.check_output([*args, BASE + name])


def metadata(name):
    local = ROOT.parent / ("BBBC021_v1_" + name)
    if not local.exists():
        local.write_bytes(fetch(name))
    with local.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class RemoteZip(io.BufferedIOBase):
    """Read the central directory once and cache the current member's bytes."""

    def __init__(self):
        self.pos = 0
        self.start = 0
        self.data = b""

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = [0, self.pos, SIZE][whence] + offset
        return self.pos

    def read(self, n=-1):
        end = SIZE if n < 0 else min(SIZE, self.pos + n)
        if self.pos >= end:
            return b""
        if self.pos < self.start or end > self.start + len(self.data):
            self.start = max(0, SIZE - 180000) if end == SIZE else self.pos
            stop = min(SIZE, max(end, self.pos + 512))
            self.data = fetch(f"images_{PLATE}.zip", f"{self.start}-{stop - 1}")
            if len(self.data) != stop - self.start:
                raise IOError("Unexpected byte range from Broad")
        block = self.data[self.pos - self.start : end - self.start]
        self.pos = end
        return block


def download(info):
    out = ROOT / Path(info.filename).name
    if out.is_file() and out.stat().st_size == info.file_size:
        return
    with zipfile.ZipFile(RemoteZip()) as archive:
        out.write_bytes(archive.read(info))
    print(out, flush=True)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    moa = {
        (r["compound"], float(r["concentration"])): r["moa"]
        for r in metadata("moa.csv")
    }
    rows = []
    for r in metadata("image.csv"):
        if r["Image_Metadata_Plate_DAPI"] != PLATE:
            continue
        well = r["Image_Metadata_Well_DAPI"]
        field = r["Image_FileName_DAPI"].split("_w1")[0]
        if well not in ("B02", "B11", "E04") or not field.endswith(("_s1", "_s2")):
            continue
        compound = r["Image_Metadata_Compound"]
        dose = float(r["Image_Metadata_Concentration"])
        condition = "control" if compound == "DMSO" else f"{compound}@{dose:g}"
        rows.append(
            [
                "train" if field.endswith("_s1") else "test",
                condition,
                moa.get((compound, dose), ""),
                *[r["Image_FileName_" + ch] for ch in CHANNELS],
            ]
        )
    if len(rows) != 6:
        raise ValueError(f"Expected six fields, found {len(rows)}")
    with zipfile.ZipFile(RemoteZip()) as archive:
        lookup = {Path(i.filename).name: i for i in archive.infolist()}
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, [lookup[f] for row in rows for f in row[3:]]))
    with (ROOT / "fields.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["split", "condition", "moa", "red", "green", "blue"])
        writer.writerows(sorted(rows))


if __name__ == "__main__":
    main()
