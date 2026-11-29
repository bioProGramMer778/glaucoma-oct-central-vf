"""Download official Harvard-GF test and training splits via HTTP Range requests with ZIP CRC verification."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import io
from pathlib import Path
import re
import struct
import time
from zipfile import ZipFile
import zlib

import numpy as np
import requests

from octvf.paths import DATA_DIR

URL = "https://huggingface.co/datasets/harvardairobotics/Harvard-GF/resolve/main/Dataset/dataset.zip"
SUMMARY_URL = "https://huggingface.co/datasets/harvardairobotics/Harvard-GF/resolve/main/ReadMe/data_summary.csv"
ARCHIVE_SIZE = 20_521_840_001
DIRECTORY_BYTES = 800_000
SPLITS = {"test": ("Test", 489), "training": ("Training", 1083)}


def get_bytes(start, size):
    response = requests.get(
        f"{URL}?range_start={start}",
        headers={"Range": f"bytes={start}-{start + size - 1}"},
        stream=True,
        timeout=(15, 40),
    )
    with response:
        response.raise_for_status()
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or not match or tuple(map(int, match.groups())) != (start, start + size - 1, ARCHIVE_SIZE):
            raise ValueError(f"Unexpected range response {response.status_code}")
        if len(response.content) != size:
            raise ValueError(f"Incomplete range at offset {start}")
        return response.content


def unpack_one(task, destination):
    info, offset = task
    output = destination / Path(info.filename).name
    if output.exists():
        with np.load(output, allow_pickle=False) as old:
            if old["rnflt"].shape == (200, 200) and old["tds"].shape == (52,):
                return output.name
    for attempt in range(4):
        try:
            record = get_bytes(offset, min(info.compress_size + 256, ARCHIVE_SIZE - offset))
            if record[:4] != b"PK\x03\x04":
                raise ValueError("Unexpected ZIP local header")
            name_size, extra_size = struct.unpack_from("<HH", record, 26)
            if record[30 : 30 + name_size].decode() != info.filename:
                raise ValueError("ZIP entry name mismatch")
            start = 30 + name_size + extra_size
            member = zlib.decompress(record[start : start + info.compress_size], -15)
            if len(member) != info.file_size or zlib.crc32(member) != info.CRC:
                raise ValueError("ZIP member CRC mismatch")
            with np.load(io.BytesIO(member), allow_pickle=False) as original:
                rnflt, td = original["rnflt"], original["tds"]
                if rnflt.shape != (200, 200) or td.shape != (52,):
                    raise ValueError(f"Unexpected shape {rnflt.shape}/{td.shape}")
                part = output.with_suffix(".part")
                with part.open("wb") as stream:
                    np.savez_compressed(stream, rnflt=rnflt, tds=td, md=original["md"])
                part.replace(output)
            return output.name
        except (requests.RequestException, ValueError, zlib.error, OSError) as err:
            if attempt == 3:
                raise RuntimeError(f"{output.name}: {err}") from err
            time.sleep(attempt + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Optional cached tail 800000 bytes of official dataset.zip")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()

    folder, expected = SPLITS[args.split]
    start = ARCHIVE_SIZE - DIRECTORY_BYTES
    tail = args.directory.read_bytes() if args.directory else get_bytes(start, DIRECTORY_BYTES)
    with ZipFile(io.BytesIO(tail)) as archive:
        records = {
            Path(item.filename).name: (item, start + item.header_offset)
            for item in archive.infolist()
            if item.filename.startswith(f"{folder}/") and item.filename.endswith(".npz")
        }

    DATA_DIR.mkdir(exist_ok=True)
    summary = DATA_DIR / "harvard_gf_summary.csv"
    if not summary.exists():
        resp = requests.get(SUMMARY_URL, timeout=(15, 40))
        resp.raise_for_status()
        summary.write_bytes(resp.content)
    with summary.open(newline="") as stream:
        selected = [row["filename"] for row in csv.DictReader(stream) if row["use"] == args.split and row["glaucoma"] == "yes"]
    if len(selected) != expected or not set(selected) <= records.keys():
        raise ValueError("Summary CSV does not match ZIP central directory")

    destination = DATA_DIR / f"HarvardGF_{args.split}"
    destination.mkdir(exist_ok=True)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(unpack_one, records[name], destination) for name in selected]
        for done, future in enumerate(as_completed(tasks), 1):
            try:
                future.result()
            except Exception as exc:
                errors.append(str(exc))
                print(errors[-1], flush=True)
            if done % 25 == 0 or done == len(tasks):
                print(f"{done - len(errors)}/{len(tasks)} extracted, failures={len(errors)}", flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
