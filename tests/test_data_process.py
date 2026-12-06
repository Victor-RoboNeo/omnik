#!/usr/bin/env python3
"""Convert download_numeric.py output to complete IK-gen EEF trajectories.

Usage (from the repository root)::

    python test/test_data_process.py --input ~/Downloads/umi_cloth_numeric

Requires only NumPy. Each episode becomes one NPZ in the input directory unless
--output is set. Poses are local per-frame increments:
delta[t] = inverse(T[t-1]) @ T[t], with an identity first frame. IK gen
integrates these increments from the robot's default EEF poses. No episode is
split or resampled. After ALL outputs have been written, the original numeric
Zarr directory and downloader cache are deleted.

The public numeric release has no timestamps. The default 60000/1001 Hz is an
explicit assumption; --fps sets the timebase and does not resample the data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np


ASSUMED_FPS = 60000 / 1001
ROBOT_ORDER = (1, 0)  # Official UMI convention: robot1 left, robot0 right.


def read_numeric_zarr(directory: Path) -> np.ndarray:
    """Read the uncompressed Zarr v2 arrays selected by download_numeric.py."""
    metadata = json.loads((directory / ".zarray").read_text())
    if metadata["zarr_format"] != 2:
        raise ValueError(f"Expected Zarr v2: {directory}")
    if metadata["compressor"] is not None or metadata["filters"]:
        raise ValueError(f"Expected uncompressed numeric chunks: {directory}")
    shape, chunks = tuple(metadata["shape"]), tuple(metadata["chunks"])
    dtype, order = np.dtype(metadata["dtype"]), metadata["order"]
    result = np.full(shape, metadata.get("fill_value", 0) or 0, dtype=dtype, order=order)
    grid = tuple((size + chunk - 1) // chunk for size, chunk in zip(shape, chunks))
    separator = metadata.get("dimension_separator", ".")
    for coordinate in np.ndindex(*grid):
        chunk_path = directory / separator.join(map(str, coordinate))
        if not chunk_path.exists():  # Zarr permits implicit fill-value chunks.
            continue
        block = np.frombuffer(chunk_path.read_bytes(), dtype=dtype).reshape(chunks, order=order)
        starts = tuple(index * chunk for index, chunk in zip(coordinate, chunks))
        sizes = tuple(min(chunk, size - start) for chunk, size, start in zip(chunks, shape, starts))
        destination = tuple(slice(start, start + size) for start, size in zip(starts, sizes))
        result[destination] = block[tuple(slice(0, size) for size in sizes)]
    return result


def rotvec_to_quaternion(rotvec: np.ndarray) -> np.ndarray:
    """Axis-angle rotation vector in radians -> unit quaternion in wxyz order."""
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    vector = rotvec * (0.5 * np.sinc(angle / (2 * np.pi)))
    quaternion = np.concatenate((np.cos(angle / 2), vector), axis=-1)
    quaternion /= np.linalg.norm(quaternion, axis=-1, keepdims=True)
    flips = np.where(np.sum(quaternion[1:] * quaternion[:-1], axis=-1) < 0, -1.0, 1.0)
    initial = np.where(quaternion[0, :, 0] < 0, -1.0, 1.0)[None]
    signs = np.cumprod(np.concatenate((initial, flips), axis=0), axis=0)
    return quaternion * signs[..., None]


def quaternion_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    scalar = a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    vector = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((scalar, vector), axis=-1)


def quaternion_apply(quaternion: np.ndarray, vector: np.ndarray) -> np.ndarray:
    cross = 2 * np.cross(quaternion[..., 1:], vector)
    return vector + quaternion[..., :1] * cross + np.cross(quaternion[..., 1:], cross)


def incremental_poses(positions: np.ndarray, quaternions: np.ndarray) -> np.ndarray:
    """Compute SE(3) increments in the preceding frame's local coordinates."""
    result = np.zeros((*positions.shape[:2], 7), dtype=np.float64)
    result[0, :, 3] = 1.0
    inverse = quaternions[:-1].copy()
    inverse[..., 1:] *= -1
    result[1:, :, :3] = quaternion_apply(inverse, np.diff(positions, axis=0))
    result[1:, :, 3:] = quaternion_multiply(inverse, quaternions[1:])
    result[..., 3:] /= np.linalg.norm(result[..., 3:], axis=-1, keepdims=True)
    return result.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Downloader output directory, or its source/ directory; raw data will be deleted after conversion")
    parser.add_argument("--output", type=Path, default=None, help="Directory for complete-episode NPZ files. Defaults to the input directory.")
    parser.add_argument("--fps", type=float, default=ASSUMED_FPS, help="Assumed source FPS; changes timestamps, without resampling")
    parser.add_argument("--eef-names", nargs=2, default=["left_tcp", "right_tcp"], metavar=("LEFT", "RIGHT"), help="EEF names matching the target robot configuration")
    args = parser.parse_args()
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")

    input_root = args.input.expanduser().resolve()
    source = input_root / "source" if (input_root / "source/meta/episode_ends/.zarray").is_file() else input_root
    output = input_root if args.output is None else args.output.expanduser().resolve()
    if output != source and source in output.parents:
        parser.error("--output is inside the original source directory, which will be deleted")
    download_root = source.parent if source.name == "source" else None
    manifest_path = download_root / "DOWNLOAD_MANIFEST.json" if download_root else None
    manifest = json.loads(manifest_path.read_text()) if manifest_path and manifest_path.is_file() else {}
    ends = read_numeric_zarr(source / "meta/episode_ends")
    arrays = {
        (robot, field): read_numeric_zarr(source / "data" / f"robot{robot}_{field}")
        for robot in ROBOT_ORDER
        for field in ("eef_pos", "eef_rot_axis_angle", "gripper_width")
    }
    positions = np.stack([arrays[robot, "eef_pos"] for robot in ROBOT_ORDER], axis=1).astype(np.float64)
    rotvec = np.stack([arrays[robot, "eef_rot_axis_angle"] for robot in ROBOT_ORDER], axis=1).astype(np.float64)
    gripper = np.stack([arrays[robot, "gripper_width"].reshape(len(positions), -1)[:, 0] for robot in ROBOT_ORDER], axis=1)
    if ends.ndim != 1 or not len(ends) or np.any(np.diff(np.r_[0, ends]) <= 0) or int(ends[-1]) != len(positions):
        raise ValueError("episode_ends must partition all source frames into complete episodes")
    if any(len(values) != len(positions) or not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError("Source numeric arrays have inconsistent lengths or non-finite values")

    output.mkdir(parents=True, exist_ok=True)
    records, begin = [], 0
    for episode, end_value in enumerate(ends):
        end = int(end_value)
        quaternion = rotvec_to_quaternion(rotvec[begin:end])
        eef_poses = incremental_poses(positions[begin:end], quaternion)
        metadata = {
            "dataset": "UMI bimanual_cloth_folding",
            "source_episode_index": episode,
            "source_frame_range_half_open": [begin, end],
            "source_robot_order": list(ROBOT_ORDER),
            "source_coordinate_frame": "shared_source_table_tag_frame",
            "source_pose_mode": "absolute",
            "pose_mode": "relative",
            "coordinate_frame": "default_eef",
            "increment_convention": "delta[t] = inverse(T_source[t-1]) @ T_source[t]; delta[0] = identity",
            "ik_gen_integration": "T_target[t] = T_target[t-1] @ delta[t], anchored at robot default EEF pose",
            "position_unit": "m",
            "quaternion_order": "wxyz",
            "native_fps": None,
            "fps_is_assumed": True,
            "assumed_fps": args.fps,
            "resampled": False,
            "source_url": manifest.get("url"),
            "source_etag": manifest.get("etag"),
        }
        destination = output / f"episode_{episode:06d}.npz"
        temporary = destination.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                eef_poses=eef_poses,
                eef_names=np.asarray(args.eef_names),
                time_s=np.arange(end - begin, dtype=np.float64) / args.fps,
                fps=np.asarray(args.fps),
                fps_is_assumed=np.asarray(True),
                pose_mode=np.asarray("relative"),
                coordinate_frame=np.asarray("default_eef"),
                quaternion_order=np.asarray("wxyz"),
                gripper=gripper[begin:end].astype(np.float32),
                source_frame_index=np.arange(begin, end, dtype=np.int64),
                source_initial_eef_poses=np.concatenate((positions[begin], quaternion[0]), axis=-1),
                metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
            )
        temporary.replace(destination)
        records.append({"path": destination.name, "episode": episode, "frames": end - begin})
        print(f"[{episode + 1}/{len(ends)}] {destination.name}: {end - begin} frames", flush=True)
        begin = end

    index = {
        "dataset": "UMI bimanual_cloth_folding",
        "eef_names": args.eef_names,
        "pose_mode": "relative",
        "coordinate_frame": "default_eef",
        "quaternion_order": "wxyz",
        "fps": args.fps,
        "fps_is_assumed": True,
        "total_frames": len(positions),
        "trajectories": records,
        "raw_source_deleted_after_export": str(source),
    }
    index_path = output / "index.json"
    temporary_index = output / "index.json.tmp"
    temporary_index.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    temporary_index.replace(index_path)

    # All complete episodes and their index are now saved. Never delete on a
    # conversion/write failure; keep code, download manifests, and other data.
    # Writing into the source directory itself keeps the new NPZ files and
    # removes only the numeric Zarr payload.
    if source == output:
        for name in ("data", "meta", ".zgroup", ".zattrs", ".zmetadata", ".zarray"):
            path = source / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.is_file():
                path.unlink()
    else:
        shutil.rmtree(source)
    if download_root is not None:
        cache = download_root / "zip_index_cache"
        if cache.is_dir() and cache != output and cache not in output.parents:
            shutil.rmtree(cache)
    print(f"Saved {len(records)} complete trajectories to {output}", flush=True)
    print(f"Deleted original numeric data: {source}", flush=True)


if __name__ == "__main__":
    main()
