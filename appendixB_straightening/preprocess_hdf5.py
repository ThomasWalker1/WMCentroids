"""
Consolidate per-episode .pth observation files into a single HDF5 file for
fast sequential I/O, replacing both the full-episode and per-frame .pth layouts.

HDF5 layout:
  frames          : [total_frames, H, W, C]  uint8  (chunked per frame, no compression)
  episode_starts  : [N_episodes + 1]          int64  (CSR-style offsets into frames)

Usage:
    python preprocess_hdf5.py --data_dir /path/to/point_maze/obses
    python preprocess_hdf5.py --data_dir /path/to/point_maze/obses --out /fast/disk/obses.h5
"""

import argparse
import numpy as np
import h5py
import torch
from pathlib import Path
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True,
                        help="Path to the obses/ directory containing episode_XXX.pth files")
    parser.add_argument("--out", default=None,
                        help="Output HDF5 path (default: <data_dir>/obses.h5)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_path = Path(args.out) if args.out else data_dir / "obses.h5"

    episode_files = sorted(
        f for f in data_dir.glob("episode_*.pth") if "_frame_" not in f.name
    )
    if not episode_files:
        raise FileNotFoundError(f"No episode_XXX.pth files found in {data_dir}")

    print(f"Found {len(episode_files)} episodes. Scanning frame counts...")
    episode_lengths = []
    for ep_path in tqdm(episode_files, desc="Scanning"):
        ep = torch.load(ep_path, map_location="cpu")
        episode_lengths.append(ep.shape[0])

    sample = torch.load(episode_files[0], map_location="cpu")
    _, H, W, C = sample.shape
    total_frames = sum(episode_lengths)
    print(f"Total frames: {total_frames}, frame shape: ({H}, {W}, {C})")

    episode_starts = np.zeros(len(episode_files) + 1, dtype=np.int64)
    for i, length in enumerate(episode_lengths):
        episode_starts[i + 1] = episode_starts[i] + length

    print(f"Writing to {out_path} ...")
    with h5py.File(out_path, "w") as f:
        frames_ds = f.create_dataset(
            "frames",
            shape=(total_frames, H, W, C),
            dtype=np.uint8,
            chunks=(1, H, W, C),  # one frame per chunk — optimal for per-frame random access
            compression=None,     # no compression — maximise read throughput
        )
        f.create_dataset("episode_starts", data=episode_starts)

        for ep_idx, ep_path in enumerate(tqdm(episode_files, desc="Writing")):
            ep = torch.load(ep_path, map_location="cpu").numpy()
            s = int(episode_starts[ep_idx])
            e = int(episode_starts[ep_idx + 1])
            frames_ds[s:e] = ep

    print("Done.")
    print()
    print("Enable fast loading by setting USE_HDF5=true when training:")
    print("  USE_HDF5=true bash train_point_maze_three_variants.sh")


if __name__ == "__main__":
    main()
