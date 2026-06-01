"""
Visualize LCH centroids computed across a trajectory.

Produces a multi-panel PDF (or PNG) with:

  Panel A  PCA projections of centroids per layer, coloured by time —
           one subplot per selected layer.  Points that are close in
           time are close in colour, so a smooth gradient means the
           encoder's local expert evolves continuously along the
           trajectory.

  Panel B  Centroid L2-norm over time per layer.  A spike or trend in
           a specific layer signals that layer is responding to a
           prominent scene change.

  Panel C  Frame-to-frame centroid displacement ||c_{t+1} - c_t|| per
           layer — highlights where the scene changes are sharpest.

  Panel D  (optional, requires --pixels in the .pt file) Frame
           thumbnails sampled uniformly along the trajectory.

Usage:
    python analyze_centroids.py centroids_pusht_ep0.pt
    python analyze_centroids.py centroids_pusht_ep0.pt --layers 0 3 6 11
    python analyze_centroids.py centroids_pusht_ep0.pt --output fig.pdf --no-thumbnails
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data(path: str):
    """Returns (encoder_centroids, predictor_centroids_or_None, pixels_or_None)."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(data, dict):
        enc  = data["centroids"].float()                       # (T, L, D)
        pred = data["predictor_centroids"].float() if "predictor_centroids" in data else None
        pixels = data.get("pixels")
    else:
        enc    = data.float()
        pred   = None
        pixels = None
    return enc, pred, pixels


def pca2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, PCA]:
    """Project (N, D) → (N, 2) with PCA, ignoring NaN rows.

    Returns:
        xy_full  (N, 2) — NaN rows remain NaN in the output.
        valid    (N,) bool mask of non-NaN rows used to fit PCA.
        pca      fitted PCA object.
    """
    valid = ~np.isnan(X).any(axis=1)
    if valid.sum() < 2:
        raise ValueError("Fewer than 2 valid (non-NaN) frames — cannot run PCA.")
    pca = PCA(n_components=2)
    xy_full = np.full((len(X), 2), np.nan)
    xy_full[valid] = pca.fit_transform(X[valid])
    return xy_full, valid, pca


def trajectory_line_collection(xy: np.ndarray, cmap="plasma", lw=1.0, alpha=0.8):
    """Build a LineCollection from (T, 2) points coloured by time index."""
    T = len(xy)
    points = xy[:, None, :]                              # (T, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)  # (T-1, 2, 2)
    colors = np.linspace(0, 1, T - 1)
    lc = LineCollection(segments, cmap=cmap, norm=plt.Normalize(0, 1),
                        linewidth=lw, alpha=alpha)
    lc.set_array(colors)
    return lc


def add_colorbar_time(fig, ax, T: int, cmap="plasma", label="time step"):
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, T - 1))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label, fontsize=7)
    cb.ax.tick_params(labelsize=6)


def frames_to_rgb(pixels: torch.Tensor) -> np.ndarray:
    """Convert (T, C, H, W) tensor → (T, H, W, 3) uint8 numpy for imshow.

    Handles both raw [0,255] uint8, raw [0,1] float, and ImageNet-normalised
    float (identified by having negative values — reverses the normalization).
    """
    p = pixels.float()
    if p.min() < 0.0:
        # ImageNet-normalised: reverse mean/std
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        std  = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        p = p * std[None, :, None, None] + mean[None, :, None, None]
    elif p.max() > 1.0:
        p = p / 255.0
    p = p.clamp(0, 1)
    p = p.permute(0, 2, 3, 1).numpy()
    if p.shape[-1] == 1:
        p = np.repeat(p, 3, axis=-1)
    return (p * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Individual panels
# ---------------------------------------------------------------------------

def plot_pca_panel(fig, axes, centroids: np.ndarray, layers: list[int], cmap="plasma"):
    """
    Panel A: PCA scatter + trajectory line for each selected layer.
    centroids: (T, L, D)
    axes: flat array of len(layers) Axes objects.
    """
    T, L, D = centroids.shape
    for ax, l in zip(axes, layers):
        xy, valid, pca = pca2d(centroids[:, l, :])   # (T, 2), NaN where invalid
        var = pca.explained_variance_ratio_[:2] * 100
        n_dropped = (~valid).sum()

        # trajectory line coloured by time (only valid segments)
        lc = trajectory_line_collection(xy[valid], cmap=cmap, lw=0.8, alpha=0.7)
        ax.add_collection(lc)

        # scatter dots coloured by time index (valid frames only)
        t_norm = np.linspace(0, 1, T)[valid]
        ax.scatter(xy[valid, 0], xy[valid, 1], c=t_norm,
                   cmap=cmap, s=10, zorder=3, edgecolors="none")

        # mark start / end using first/last valid frame
        first, last = np.where(valid)[0][[0, -1]]
        ax.scatter(*xy[first], marker="o", s=60, color="white", edgecolors="black",
                   linewidths=0.8, zorder=5)
        ax.scatter(*xy[last], marker="*", s=80, color="white", edgecolors="black",
                   linewidths=0.8, zorder=5)

        title = f"layer {l}"
        if n_dropped:
            title += f"  ({n_dropped} NaN dropped)"
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=6)
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=6)
        ax.tick_params(labelsize=6)
        ax.autoscale()

    add_colorbar_time(fig, axes[-1], T, cmap=cmap)


def plot_norm_panel(ax, centroids: np.ndarray, layers: list[int], cmap="tab20"):
    """Panel B: centroid L2-norm over time, one line per layer."""
    T, L, D = centroids.shape
    colors = plt.colormaps[cmap](np.linspace(0, 1, len(layers)))
    for color, l in zip(colors, layers):
        norms = np.linalg.norm(centroids[:, l, :], axis=-1)   # (T,)
        ax.plot(norms, color=color, lw=1.0, label=f"L{l}")
    ax.set_xlabel("frame", fontsize=8)
    ax.set_ylabel(r"$\|\mathbf{c}_t^\ell\|_2$", fontsize=8)
    ax.set_title("Centroid norm over time", fontsize=9)
    ax.legend(fontsize=6, ncol=3, loc="upper right")
    ax.tick_params(labelsize=7)


def plot_displacement_panel(ax, centroids: np.ndarray, layers: list[int], cmap="tab20"):
    """Panel C: frame-to-frame centroid displacement per layer."""
    T, L, D = centroids.shape
    colors = plt.colormaps[cmap](np.linspace(0, 1, len(layers)))
    for color, l in zip(colors, layers):
        delta = np.linalg.norm(np.diff(centroids[:, l, :], axis=0), axis=-1)  # (T-1,)
        ax.plot(delta, color=color, lw=1.0, label=f"L{l}")
    ax.set_xlabel("frame", fontsize=8)
    ax.set_ylabel(r"$\|\mathbf{c}_{t+1}^\ell - \mathbf{c}_t^\ell\|_2$", fontsize=8)
    ax.set_title("Frame-to-frame centroid displacement", fontsize=9)
    ax.legend(fontsize=6, ncol=3, loc="upper right")
    ax.tick_params(labelsize=7)


def plot_thumbnails(axes, pixels: torch.Tensor, indices: list[int]):
    """Panel D: frame thumbnails at the given indices."""
    rgb = frames_to_rgb(pixels)
    for ax, idx in zip(axes, indices):
        ax.imshow(rgb[idx])
        ax.set_title(f"t={idx}", fontsize=7)
        ax.axis("off")


# ---------------------------------------------------------------------------
# Per-row figures
# ---------------------------------------------------------------------------

def _title(centroids: np.ndarray) -> str:
    T, L, D = centroids.shape
    return f"LCH Centroids — encoder MLP blocks, CLS token  (T={T}, L={L}, D={D})"


def build_pca_figure(
    centroids: np.ndarray,
    layers: list[int],
    cmap_traj: str = "plasma",
) -> plt.Figure:
    """Panel A: PCA trajectory per selected layer."""
    T, L, D = centroids.shape
    n_pca = len(layers)
    fig, axes = plt.subplots(
        1, n_pca,
        figsize=(max(3.2 * n_pca, 12), 4),
        constrained_layout=True,
    )
    if n_pca == 1:
        axes = [axes]
    plot_pca_panel(fig, axes, centroids, layers, cmap=cmap_traj)
    fig.suptitle(_title(centroids), fontsize=9)
    return fig


def build_timeseries_figure(
    centroids: np.ndarray,
    layers: list[int],
) -> plt.Figure:
    """Panels B + C: centroid norm and frame-to-frame displacement."""
    fig, (ax_norm, ax_disp) = plt.subplots(
        1, 2, figsize=(12, 3.5), constrained_layout=True
    )
    plot_norm_panel(ax_norm, centroids, layers)
    plot_displacement_panel(ax_disp, centroids, layers)
    fig.suptitle(_title(centroids), fontsize=9)
    return fig


def build_thumbnails_figure(
    pixels: torch.Tensor,
    n_thumbnails: int = 8,
) -> plt.Figure:
    """Panel D: uniformly sampled frame thumbnails."""
    T = pixels.shape[0]
    indices = np.linspace(0, T - 1, n_thumbnails, dtype=int).tolist()
    fig, axes = plt.subplots(
        1, n_thumbnails,
        figsize=(2.0 * n_thumbnails, 2.2),
        constrained_layout=True,
    )
    plot_thumbnails(axes, pixels, indices)
    return fig


# ---------------------------------------------------------------------------
# Per-layer animation
# ---------------------------------------------------------------------------

def build_layer_animation(
    centroids: np.ndarray,
    pixels: torch.Tensor,
    layer: int,
    component: str = "encoder",
    cmap: str = "plasma",
    fps: int = 10,
) -> tuple[plt.Figure, animation.FuncAnimation]:
    """
    Two-panel animation for a single layer:
      left  — video frame at time t
      right — PCA centroid trajectory up to t, coloured by time
    """
    T = centroids.shape[0]
    xy, valid, pca = pca2d(centroids[:, layer, :])   # (T, 2), NaN where invalid
    var = pca.explained_variance_ratio_[:2] * 100
    rgb = frames_to_rgb(pixels)               # (T, H, W, 3) uint8
    cmap_obj = plt.colormaps[cmap]
    t_colors = cmap_obj(np.linspace(0, 1, T))

    fig, (ax_img, ax_pca) = plt.subplots(
        1, 2, figsize=(10, 4.2), constrained_layout=True
    )
    fig.suptitle(
        f"{component}  layer {layer}  |  PCA centroid trajectory"
        f"  (PC1 {var[0]:.1f}%, PC2 {var[1]:.1f}%)",
        fontsize=9,
    )

    # --- image panel ---
    im = ax_img.imshow(rgb[0])
    ax_img.axis("off")
    frame_title = ax_img.set_title("t = 0", fontsize=9)

    # --- PCA panel: fixed axes, faint full-trajectory background ---
    xy_v = xy[valid]
    pad_x = (xy_v[:, 0].max() - xy_v[:, 0].min()) * 0.08 + 1e-6
    pad_y = (xy_v[:, 1].max() - xy_v[:, 1].min()) * 0.08 + 1e-6
    ax_pca.set_xlim(xy_v[:, 0].min() - pad_x, xy_v[:, 0].max() + pad_x)
    ax_pca.set_ylim(xy_v[:, 1].min() - pad_y, xy_v[:, 1].max() + pad_y)
    ax_pca.plot(xy_v[:, 0], xy_v[:, 1], color="gray", lw=0.6, alpha=0.2, zorder=1)
    ax_pca.set_xlabel(f"PC1 ({var[0]:.1f}%)", fontsize=8)
    ax_pca.set_ylabel(f"PC2 ({var[1]:.1f}%)", fontsize=8)
    ax_pca.tick_params(labelsize=7)

    # colorbar for time
    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=plt.Normalize(0, T - 1))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax_pca, fraction=0.04, pad=0.03)
    cb.set_label("time step", fontsize=7)
    cb.ax.tick_params(labelsize=6)

    # animated elements
    scat = ax_pca.scatter([], [], s=8, zorder=3, edgecolors="none")
    (curr_pt,) = ax_pca.plot([], [], "o", ms=9, color="white", mec="black",
                              mew=0.9, zorder=5)

    def init():
        scat.set_offsets(np.empty((0, 2)))
        curr_pt.set_data([], [])
        return scat, curr_pt, im, frame_title

    def update(t):
        im.set_data(rgb[t])
        frame_title.set_text(f"t = {t}")
        scat.set_offsets(xy[: t + 1])
        scat.set_facecolor(t_colors[: t + 1])
        curr_pt.set_data([xy[t, 0]], [xy[t, 1]])
        return scat, curr_pt, im, frame_title

    anim = animation.FuncAnimation(
        fig, update, frames=T, init_func=init,
        blit=True, interval=1000 // fps,
    )
    return fig, anim


def save_animation(anim: animation.FuncAnimation, path: Path, fps: int, dpi: int):
    """Save to .mp4 (ffmpeg) or fall back to .gif (pillow) if ffmpeg unavailable."""
    if path.suffix != ".gif" and animation.FFMpegWriter.isAvailable():
        writer = animation.FFMpegWriter(
            fps=fps, codec="libx264",
            extra_args=["-pix_fmt", "yuv420p"],
        )
        anim.save(path, writer=writer, dpi=dpi)
    else:
        gif_path = path.with_suffix(".gif")
        if gif_path != path:
            print(f"  ffmpeg not found — saving as {gif_path}")
        anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=dpi)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pick_layers(L: int, requested: list[int] | None) -> list[int]:
    if requested is not None:
        return sorted(set(requested))
    n = min(6, L)
    return np.linspace(0, L - 1, n, dtype=int).tolist()


def _save_fig(fig: plt.Figure, path: Path, dpi: int):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  saved → {path}")
    plt.close(fig)


def _save_component(
    centroids: np.ndarray,
    pixels,
    component: str,
    out_dir: Path,
    layers: list[int],
    args,
    fmt: str,
    show_thumbnails: bool = False,
):
    """Save all static figures and (optionally) animations for one component."""
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_fig(
        build_pca_figure(centroids, layers, cmap_traj=args.cmap),
        out_dir / f"pca.{fmt}", args.dpi,
    )
    _save_fig(
        build_timeseries_figure(centroids, layers),
        out_dir / f"timeseries.{fmt}", args.dpi,
    )
    if show_thumbnails and pixels is not None:
        _save_fig(
            build_thumbnails_figure(pixels, n_thumbnails=args.thumbnails),
            out_dir / f"thumbnails.{fmt}", args.dpi,
        )

    if args.animate:
        if pixels is None:
            print(f"  skipping {component} animations — no pixels saved")
        else:
            for l in layers:
                anim_path = out_dir / f"layer_{l:02d}.{args.anim_fmt}"
                print(f"  rendering {component} layer {l} animation → {anim_path}")
                fig_a, anim = build_layer_animation(
                    centroids, pixels, layer=l,
                    component=component, cmap=args.cmap, fps=args.fps,
                )
                save_animation(anim, anim_path, fps=args.fps, dpi=args.dpi)
                plt.close(fig_a)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Visualise LCH centroids along a trajectory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("centroids_file", help=".pt file produced by compute_centroids.py")
    p.add_argument(
        "--layers", nargs="+", type=int, default=None,
        help="Layer indices for both components. Defaults to 6 evenly spaced.",
    )
    p.add_argument("--output", default=None,
                   help="Output directory. Defaults to <stem>_analysis/")
    p.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"],
                   help="Format for static figures.")
    p.add_argument("--thumbnails", type=int, default=6, metavar="N",
                   help="Number of frame thumbnails. Requires --save-pixels.")
    p.add_argument("--no-thumbnails", action="store_true",
                   help="Skip thumbnails even if pixels are present.")
    p.add_argument("--cmap", default="plasma",
                   help="Matplotlib colormap for trajectory colouring.")
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--animate", action="store_true",
                   help="Save per-layer animations (requires --save-pixels).")
    p.add_argument("--fps", type=int, default=10,
                   help="Frames per second for animations.")
    p.add_argument("--anim-fmt", default="mp4", choices=["mp4", "gif"],
                   help="Animation container format.")
    return p.parse_args()


def main():
    args = parse_args()

    src = Path(args.centroids_file)
    out_dir = Path(args.output) if args.output else src.with_name(src.stem + "_analysis")

    print(f"loading {src}")
    enc_t, pred_t, pixels = load_data(src)
    enc = enc_t.numpy()     # (T, L, D)
    T, L, D = enc.shape
    print(f"  encoder:   T={T}, L={L}, D={D}")

    if pred_t is not None:
        pred = pred_t.numpy()
        print(f"  predictor: T={pred.shape[0]}, L={pred.shape[1]}, D={pred.shape[2]}")
    else:
        pred = None
        print("  no predictor_centroids in file")

    if pixels is not None:
        print(f"  pixels: {tuple(pixels.shape)}")
    else:
        print("  no pixels — thumbnails and animations will be skipped")

    enc_layers  = _pick_layers(L, args.layers)
    print(f"  encoder layers:   {enc_layers}")

    print(f"\nwriting encoder figures → {out_dir / 'encoder'}/")
    _save_component(
        enc, pixels, component="encoder",
        out_dir=out_dir / "encoder",
        layers=enc_layers, args=args, fmt=args.fmt,
        show_thumbnails=not args.no_thumbnails,
    )

    if pred is not None:
        pred_layers = _pick_layers(pred.shape[1], args.layers)
        print(f"  predictor layers: {pred_layers}")
        print(f"\nwriting predictor figures → {out_dir / 'predictor'}/")
        _save_component(
            pred, pixels, component="predictor",
            out_dir=out_dir / "predictor",
            layers=pred_layers, args=args, fmt=args.fmt,
            show_thumbnails=False,  # thumbnails are the same; only save once
        )

    print(f"\ndone — all outputs in {out_dir}/")


if __name__ == "__main__":
    main()
