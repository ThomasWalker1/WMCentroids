"""
Split per-episode .pth files into per-frame .pth files for faster NFS data loading.

Each episode_XXX.pth (shape [T, H, W, C] uint8) becomes T files:
  episode_XXX_frame_YYY.pth  (shape [H, W, C] uint8)

Training then uses use_frame_files=True so workers load only the 3-4
frames actually needed per sample instead of the full episode.

Usage:
    python preprocess_frame_files.py --data_dir /path/to/point_maze/obses
    python preprocess_frame_files.py --data_dir /path/to/point_maze/obses --workers 8
"""

import argparse
import torch
from pathlib import Path
from multiprocessing import Pool
from tqdm import tqdm


def process_episode(args):
    episode_path, out_dir, skip_existing = args
    ep = torch.load(episode_path, map_location="cpu")  # [T, H, W, C] uint8
    idx = int(episode_path.stem.split("_")[1])
    for frame_idx in range(ep.shape[0]):
        out_path = out_dir / f"episode_{idx:03d}_frame_{frame_idx:03d}.pth"
        if skip_existing and out_path.exists():
            continue
        torch.save(ep[frame_idx], out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True,
                        help="Path to the obses/ directory containing episode_XXX.pth files")
    parser.add_argument("--workers", type=int, default=16,
                        help="Number of parallel worker processes (default: 16)")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip frames that already exist (default: True)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    episode_files = sorted(f for f in data_dir.glob("episode_*.pth") if "_frame_" not in f.name)
    if not episode_files:
        raise FileNotFoundError(f"No episode_XXX.pth files found in {data_dir}")

    print(f"Found {len(episode_files)} episodes in {data_dir}")
    print(f"Writing frame files to same directory with {args.workers} workers...")

    tasks = [(ep, data_dir, args.skip_existing) for ep in episode_files]
    with Pool(processes=args.workers) as pool:
        list(tqdm(pool.imap_unordered(process_episode, tasks), total=len(tasks), unit="episode"))

    print("Done.")
    print()
    print("Now enable fast loading by adding these overrides when training:")
    print("  dataset.use_frame_files=true")


if __name__ == "__main__":
    main()
