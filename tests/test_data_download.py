#!/usr/bin/env python3
"""Extract numeric original UMI cloth-folding arrays with HTTP Range requests.

The 14.7 GB ZIP is never downloaded in full. Its central directory is cached,
then selected proprioception/Zarr metadata members are read by byte range.
Images, videos and their data chunks are skipped.
"""

from __future__ import annotations

import argparse
import binascii
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import urllib.request
import zipfile


URL = "https://real.stanford.edu/umi/data/bimanual_cloth_folding/bimanual_cloth_folding.zarr.zip"
REPOSITORY = "real-stanford/universal_manipulation_interface"
PROJECT_URL = "https://umi-gripper.github.io/"
MAX_MEMBER_BYTES = 350_000_000


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def get_bytes(url, *, maximum=3_000_000):
    request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read(maximum + 1)
    if len(data) > maximum:
        raise RuntimeError(f"Unexpectedly large text source: {url}")
    return data


class HTTPRangeReader(io.RawIOBase):
    """Seekable ZIP input requiring exact HTTP 206 range semantics."""

    def __init__(self, url, root):
        super().__init__()
        self.url = url
        self.root = root
        self.cache = root / "zip_index_cache"
        self.cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=60
        ) as response:
            self.size = int(response.headers["Content-Length"])
            self.etag = response.headers["ETag"]
            self.last_modified = response.headers.get("Last-Modified")
            if response.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise RuntimeError("Remote archive does not advertise byte ranges")
        identity = {"url": url, "size": self.size, "etag": self.etag}
        identity_file = self.cache / "remote_identity.json"
        if identity_file.exists():
            if json.loads(identity_file.read_text()) != identity:
                raise RuntimeError(
                    "Remote archive changed; use a fresh output directory"
                )
        else:
            write_json(identity_file, identity)
        self.position = 0
        self.network_bytes = 0
        self.request_count = 0
        self.cache_bytes = 0
        self.buffers = []

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError("Unknown seek mode")
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = position
        return position

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        length = min(size, self.size - self.position)
        if length <= 0:
            return b""
        if length > 128_000_000:
            raise RuntimeError("Refusing a range larger than 128 MB")
        start, end = self.position, self.position + length - 1
        for begin, payload in self.buffers:
            if begin <= start and end < begin + len(payload):
                data = payload[start - begin : end - begin + 1]
                self.position += len(data)
                return data
        cached = self.cache / f"bytes_{start}_{end}.bin"
        if cached.exists():
            data = cached.read_bytes()
            if len(data) != length:
                raise RuntimeError(f"Truncated range cache: {cached}")
            self.cache_bytes += len(data)
        else:
            request = urllib.request.Request(
                self.url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "If-Match": self.etag,
                    "Accept-Encoding": "identity",
                },
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                expected = f"bytes {start}-{end}/{self.size}"
                if response.status != 206:
                    raise RuntimeError(f"Expected 206, received {response.status}")
                if response.headers.get("Content-Range") != expected:
                    raise RuntimeError("Server returned an unexpected Content-Range")
                if response.headers.get("ETag") != self.etag:
                    raise RuntimeError("Archive ETag changed during download")
                data = response.read(length + 1)
            if len(data) != length:
                raise RuntimeError(f"Range length mismatch: {len(data)} != {length}")
            self.network_bytes += len(data)
            self.request_count += 1
            # Cache ZIP directory reads. Tiny member-header ranges are cheap;
            # their actual extracted data already live under source/.
            if length >= 65_536:
                cached.write_bytes(data)
        self.position += len(data)
        return data


def selected_member(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive path: {name}")
    if name.endswith("/"):
        return False
    if path.name in {".zgroup", ".zattrs", ".zmetadata", ".zarray"}:
        return True
    if "meta" in path.parts:
        return True
    if "data" not in path.parts:
        return False
    index = path.parts.index("data")
    field = path.parts[index + 1]
    return bool(re.match(r"robot[01]_", field)) or field in {
        "timestamp",
        "timestamps",
        "time",
        "fps",
        "frequency",
    }


def source_evidence(root):
    directory = root / "upstream"
    directory.mkdir(exist_ok=True)
    identity_file = directory / "sources.json"
    if identity_file.exists():
        return json.loads(identity_file.read_text())
    commit = json.loads(
        get_bytes(f"https://api.github.com/repos/{REPOSITORY}/commits/main")
    )["sha"]
    records = []
    for relative in (
        "README.md",
        "LICENSE",
        "scripts_slam_pipeline/06_generate_dataset_plan.py",
        "scripts_slam_pipeline/07_generate_replay_buffer.py",
    ):
        url = f"https://raw.githubusercontent.com/{REPOSITORY}/{commit}/{relative}"
        payload = get_bytes(url)
        destination = directory / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(payload)
        records.append(
            {
                "url": url,
                "path": destination.relative_to(root).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    project = get_bytes(PROJECT_URL)
    (directory / "official_project.html").write_bytes(project)
    records.append(
        {
            "url": PROJECT_URL,
            "path": "upstream/official_project.html",
            "bytes": len(project),
            "sha256": hashlib.sha256(project).hexdigest(),
        }
    )
    evidence = {"repository": REPOSITORY, "commit": commit, "files": records}
    write_json(identity_file, evidence)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    reader = HTTPRangeReader(URL, root)
    with zipfile.ZipFile(reader) as archive:
        members = archive.infolist()
        selected = [member for member in members if selected_member(member.filename)]
        numeric_bytes = sum(member.file_size for member in selected)
        compressed_bytes = sum(member.compress_size for member in selected)
        groups = sorted(
            {
                path.parts[path.parts.index("data") + 1]
                for member in members
                if "data" in (path := PurePosixPath(member.filename)).parts
                and len(path.parts) > path.parts.index("data") + 1
            }
        )
        index = {
            "url": URL,
            "archive_bytes": reader.size,
            "etag": reader.etag,
            "archive_members": len(members),
            "data_groups": groups,
            "selected_members": len(selected),
            "selected_uncompressed_bytes": numeric_bytes,
            "selected_compressed_bytes": compressed_bytes,
            "directory_network_bytes": reader.network_bytes,
            "directory_cached_bytes": reader.cache_bytes,
            "members": [
                {
                    "name": member.filename,
                    "bytes": member.file_size,
                    "compressed_bytes": member.compress_size,
                    "crc32": f"{member.CRC:08x}",
                    "compression_type": member.compress_type,
                    "local_header_offset": member.header_offset,
                }
                for member in selected
            ],
        }
        write_json(root / "ARCHIVE_NUMERIC_INDEX.json", index)
        print(
            json.dumps(
                {key: value for key, value in index.items() if key != "members"},
                indent=2,
            ),
            flush=True,
        )
        if args.list_only:
            return
        if max(numeric_bytes, compressed_bytes) > MAX_MEMBER_BYTES:
            raise RuntimeError("Selected numeric payload exceeds the 350 MB budget")
        # Read consecutive selected archive members together. This includes
        # only their ZIP headers/data descriptors, never skipped RGB chunks.
        # Without this, thousands of tiny Zarr chunks need thousands of HTTP
        # round trips despite the numeric payload being only a few MB.
        runs = []
        begin = None
        for member in sorted(members, key=lambda item: item.header_offset):
            if selected_member(member.filename):
                if begin is None:
                    begin = member.header_offset
            elif begin is not None:
                runs.append((begin, member.header_offset))
                begin = None
        if begin is not None:
            runs.append((begin, archive.start_dir))
        print(
            json.dumps(
                {
                    "numeric_contiguous_runs": len(runs),
                    "numeric_ranges_bytes": sum(end - begin for begin, end in runs),
                }
            ),
            flush=True,
        )
        for begin, end in runs:
            reader.seek(begin)
            reader.buffers.append((begin, reader.read(end - begin)))
        records = []
        for number, member in enumerate(selected, start=1):
            destination = root / "source" / member.filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = destination.read_bytes() if destination.exists() else None
            if (
                payload is None
                or len(payload) != member.file_size
                or binascii.crc32(payload) != member.CRC
            ):
                payload = archive.read(member)
                destination.write_bytes(payload)
            records.append(
                {
                    "archive_member": member.filename,
                    "path": destination.relative_to(root).as_posix(),
                    "bytes": len(payload),
                    "compressed_bytes": member.compress_size,
                    "crc32": f"{member.CRC:08x}",
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
            if number % 20 == 0 or number == len(selected):
                print(
                    json.dumps(
                        {
                            "extracted": number,
                            "total": len(selected),
                            "member": member.filename,
                        }
                    ),
                    flush=True,
                )
    evidence = source_evidence(root)
    manifest = {
        "dataset": "Original UMI bimanual cloth folding (numeric Zarr subset)",
        "url": URL,
        "project_url": PROJECT_URL,
        "archive_bytes": reader.size,
        "etag": reader.etag,
        "last_modified": reader.last_modified,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "extracted_files": len(records),
        "extracted_bytes": sum(record["bytes"] for record in records),
        "network_range_bytes_this_run": reader.network_bytes,
        "http_range_requests_this_run": reader.request_count,
        "http_validation": "Every network read required 206, exact Content-Range and stable ETag; ZIP extraction checked member CRC32",
        "images_and_videos_downloaded": False,
        "full_archive_downloaded": False,
        "code_evidence": evidence,
        "files": records,
    }
    write_json(root / "DOWNLOAD_MANIFEST.json", manifest)
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key not in {"files", "code_evidence"}
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
