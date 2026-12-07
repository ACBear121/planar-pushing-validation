"""Reconstruct the frozen MIT MCube rect1 sample using the official validation archive.

Transport uses ordinary HTTP byte ranges and validates their boundaries. Extraction
checks the official ZIP central directory, CRC-32, and per-file SHA-256 without
parsing measured signals. Data files are saved outside the code directory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

SOURCE = "https://dl.dropboxusercontent.com/s/5h3dsjorbrpmjqh/rect1_json.zip"
SOURCE_PAGE = "https://mcube.mit.edu/push-dataset/"
ARCHIVE_BYTES = 638698291
ARCHIVE_SHA256 = "c68b7a1739cf433cc385fe09bdf60f4a4d85b440eb1131e11ecf3c64713005a7"
CENTRAL_OFFSET = 632990628
CENTRAL_SHA256 = "132cbd7df1e088453dcf2758ec6b838661cf0923ae5ec6cee6f8a4b1ce4fa6f8"
ALLOCATION_SHA256 = "8bca36db24c19c5ccd62994e7b1bbccd905c43100f8c1e2dddc1320bd5df71ab"
CHUNK = 8 * 1024 * 1024
FIELDS = ["split", "s", "t_rad", "rep", "filename", "archive_member", "nbytes", "crc32", "sha256"]


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_rows(path, rows):
    partial = path.with_suffix(".incomplete")
    with partial.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def frozen_rows(allocation):
    if file_hash(allocation) != ALLOCATION_SHA256:
        raise ValueError("The sampling allocation differs from commit 363736d.")
    records = []
    with allocation.open(encoding="utf-8-sig", newline="") as file:
        for action in csv.DictReader(file):
            repetitions = []
            for token in filter(None, action["planned_reps_after_official_QC"].split("|")):
                bounds = token.split("..")
                repetitions.extend(range(int(bounds[0]), int(bounds[-1]) + 1))
            if len(repetitions) != int(action["planned_n_before_signal_QC"]):
                raise ValueError(action["action_id"])
            for rep in repetitions:
                member = action["member_template"].format(rep4=f"{rep:04d}")
                records.append(dict(split=action["split"], s=action["s"], t_rad=action["t_rad"],
                                    rep=rep, filename=Path(member).name, archive_member=member))
    if len({r["filename"] for r in records}) != 4475 or len(records) != 4475:
        raise ValueError("Sample membership is incomplete or duplicated.")
    return records


def historical_rows(allocation):
    path = allocation.parent / "inputs" / "historical_actions.csv"
    if file_hash(path) != "d335f2acdf0a6a708978b17966f1587f853e0bc96613095541faca7d24f2f539":
        raise ValueError("Historical exposure list differs from the frozen source.")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for condition in csv.DictReader(file):
            for rep in map(int, condition["reps"].split("|")):
                s, t = float(condition["s"]), float(condition["t_rad"])
                name = (f"motion_surface=plywood_shape=rect1_a=0_v=20_i=0.000_s={s:.3f}_"
                        f"t={t:.3f}_rep={rep:04d}.json")
                rows.append(dict(split=condition["use"], s=s, t_rad=t, rep=rep, filename=name,
                                 archive_member=f"rect1_json/{name}"))
    if len({r["filename"] for r in rows}) != 51:
        raise ValueError("Historical exposure list has missing or repeated records.")
    return rows


def retrieve_range(cache, start, end):
    size = end - start + 1
    dest = cache / f"{start}-{end}"
    if dest.exists() and dest.stat().st_size == size:
        return dest
    expected_range = f"bytes {start}-{end}/{ARCHIVE_BYTES}"
    for attempt in range(6):
        try:
            request = Request(SOURCE, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=90) as response:
                if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                    raise OSError("Server did not return the requested byte range")
                data = response.read(size + 1)
            if len(data) != size:
                raise OSError("Incomplete ZIP range")
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as file:
                file.write(data)
                temp_path = Path(file.name)
            temp_path.replace(dest)
            return dest
        except (OSError, EOFError) as err:
            if attempt == 5:
                raise RuntimeError(f"Unable to retrieve {expected_range}") from err
            time.sleep(min(2 ** attempt, 12))


def download_archive(archive, cache, workers):
    if archive.is_file() and archive.stat().st_size == ARCHIVE_BYTES:
        return
    cache.mkdir(parents=True, exist_ok=True)
    offsets = [(s, min(s + CHUNK, ARCHIVE_BYTES) - 1) for s in range(0, ARCHIVE_BYTES, CHUNK)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(retrieve_range, cache, *bounds) for bounds in offsets]
        for i, future in enumerate(as_completed(futures), 1):
            future.result()
            if i % 10 == 0 or i == len(futures):
                print(f"ZIP ranges verified {i}/{len(futures)}", flush=True)
    partial = archive.with_suffix(".partial")
    with partial.open("wb") as file:
        for start, end in offsets:
            file.write((cache / f"{start}-{end}").read_bytes())
    partial.replace(archive)


def capture(archive, records, output, ingest, prefix=""):
    with archive.open("rb") as source:
        source.seek(CENTRAL_OFFSET)
        if hashlib.sha256(source.read()).hexdigest() != CENTRAL_SHA256:
            raise ValueError("ZIP central directory differs from the frozen source.")
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for row in records:
            member = source.getinfo(row["archive_member"])
            data = source.read(member)  # ZipFile also checks the member CRC after decompression.
            if len(data) != member.file_size:
                raise zipfile.BadZipFile(member.filename)
            path = output / row["filename"]
            if not path.is_file() or path.read_bytes() != data:
                temp = path.with_suffix(".partial")
                temp.write_bytes(data)
                temp.replace(path)
            row.update(nbytes=len(data), crc32=f"{member.CRC:08x}", sha256=hashlib.sha256(data).hexdigest())
    write_rows(ingest / f"{prefix}trials.csv", records)
    counts = {s: sum(r["split"] == s for r in records) for s in sorted({record["split"] for record in records})}
    manifest = {"dataset_page": SOURCE_PAGE, "source_zip": SOURCE, "archive_size": archive.stat().st_size,
                "archive_sha256": ARCHIVE_SHA256, "central_sha256": CENTRAL_SHA256,
                "sample_allocation_sha256": ALLOCATION_SHA256, "counts": counts,
                "trial_manifest_sha256": file_hash(ingest / f"{prefix}trials.csv")}
    (ingest / f"{prefix}capture.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation", type=Path,
                        default=Path(__file__).resolve().parent / "design" / "sampling" / "工况分配候选.csv",
                        help="Frozen sample allocation CSV packaged under design/sampling")
    parser.add_argument("--historical", action="store_true", help="Also extract 51 historical records in a separate directory")
    parser.add_argument("--workspace", type=Path, default=Path("data"), help="Creates raw/ and ingest/ below this path")
    parser.add_argument("--archive", type=Path, help="Existing complete official ZIP; disables network when supplied")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 17))
    args = parser.parse_args()
    ingest = args.workspace / "ingest"
    ingest.mkdir(parents=True, exist_ok=True)
    records = frozen_rows(args.allocation)
    write_rows(ingest / "planned_trials.csv", records)
    archive = args.archive or (ingest / "rect1_json.zip")
    if args.archive is None:
        download_archive(archive, ingest / "ranges", args.workers)
    if not archive.is_file() or archive.stat().st_size != ARCHIVE_BYTES:
        raise ValueError("Expected complete official rect1 ZIP.")
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError("Source archive checksum differs from the verified MIT dataset snapshot.")
    capture(archive, records, args.workspace / "raw", ingest)
    if args.historical:
        capture(archive, historical_rows(args.allocation), args.workspace / "historical", ingest, "historical_")


if __name__ == "__main__":
    main()
