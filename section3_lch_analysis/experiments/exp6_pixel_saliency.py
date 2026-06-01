"""
Experiment 6: Pixel-Space Local Centroid (Saliency Maps)

Per the LCH, the centroid of a DN sub-component at input x is the row-sum of
the input-output Jacobian of that sub-component.  For a sub-component whose
INPUT is the raw pixel frame, this centroid is:

    c_pixel(x)  =  ∇_x  ∑_d  [f_module(x)]_d
                =  ∇_x  ‖f_module(x)‖_1

We compute this for both the `encoder` and the `predictor`.
For the predictor, we chain the modules according to the JEPA implementation
so the gradient flows all the way back to the image space:
    x -> encoder -> projector -> predictor(emb, act_emb) -> pred_proj -> sum -> ∇_x

We also compute the *local centroid* (the SmoothGrad analogue) by averaging
the centroid over N noisy perturbations of the input:

    c_local(x)  =  E_{ε ~ N(0, σ²)} [ c_pixel(x + ε) ]

And Integrated Gradients (IG), which attributes pixel importance as:

    IG(x)  =  (x - x') ⊙ (1/N) Σ_{k=1}^{N} ∇_x f(x' + k/N · (x - x'))

where x' is the black-image baseline (ImageNet-normalized zeros).

Outputs (in --output dir for each module)
-------------------------
  saliency/frame_XXXX.{fmt}   — per-frame figure:
                                  [input | raw | local_σ1 | local_σ2 | ... | IG | GradCAM]
  four_frames_*.{fmt}         — 4-frame evenly spaced strips per method/noise level
  saliency.pt                 — dict: indices, saliency, local_saliency_σX, ig_saliency,
                                       gradcam_saliency
  metrics.json                — insertion/deletion AUC per method (mean ± std over frames)
  metrics_curves.{fmt}        — insertion/deletion curve plot (mean ± std band)
  saliency_video.mp4 / .gif   — animation (if --animate)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from einops import rearrange
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from compute_centroids import load_model, load_trajectory
from analyze_centroids import frames_to_rgb


# ---------------------------------------------------------------------------
# Saliency computation
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
_IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225])


def get_model_score(
    model, 
    x: torch.Tensor, 
    target_module: str, 
    action: torch.Tensor = None
) -> torch.Tensor:
    """
    Runs the forward pass mirroring the explicit JEPA class structure and 
    returns the sum of its outputs to be differentiated w.r.t the input pixels.
    x shape: (1, C, H, W)
    """
    
    # Setup a hook dictionary to capture intermediate layer outputs if requested
    activations = {}
    hook_handle = None
    
    if target_module == "encoder_layer7_map":
        def get_activation(name):
            def hook(model, input, output):
                # Handle outputs whether they are tuples or plain tensors
                activations[name] = output[0] if isinstance(output, tuple) else output
            return hook
            
        # Attach hook to the 4th layer (index 3). 
        # Note: Adjust the attribute path ('blocks' vs 'layers') depending on the specific ViT/JEPA backbone
        if hasattr(model.encoder, "blocks"):
            hook_handle = model.encoder.blocks[6].register_forward_hook(get_activation("layer7"))
        elif hasattr(model.encoder, "encoder") and hasattr(model.encoder.encoder, "layer"):
            hook_handle = model.encoder.encoder.layer[6].register_forward_hook(get_activation("layer7"))
        else:
            raise AttributeError("Could not find transformer blocks/layers to attach the hook. Check model architecture.")

    # 1. Encoder Path (mirrors JEPA.encode logic)
    output = model.encoder(x, interpolate_pos_encoding=True)
    
    if target_module == "encoder_layer7_map":

        if hook_handle is not None:
            hook_handle.remove()
            
        if "layer7" not in activations:
            raise ValueError("Failed to capture layer 4 activations.")
            
        layer7_act = activations["layer7"]
        
        # The 'map' refers to the spatial patch tokens.
        # Assuming standard ViT shape: (Batch, Num_Tokens, Dim) where index 0 is the CLS token.
        # We slice [:, 1:, :] to exclude the CLS token and retain only the spatial map.
        spatial_map = layer7_act[:, 1:, :]
        return spatial_map.sum()

    pixels_emb = output.last_hidden_state[:, 0]  # CLS token
    emb = model.projector(pixels_emb)            # (1, D)
    
    # Add Time dimension for predictor: (Batch=1, Time=1, Dim)
    emb = emb.unsqueeze(1)

    if target_module == "encoder":
        # Centroid with respect to the final projected state representation
        return emb.sum()
        
    elif target_module == "predictor":
        if action is None:
            raise ValueError("Predictor requires an action to compute the forward pass.")
        
        # 2. Action Path
        # Convert action from (A_dim) -> (1, 1, A_dim) to match B, T dimensions
        batched_act = action.unsqueeze(0).unsqueeze(0).float()
        
        # --- SHAPE MISMATCH FIX ---
        # The model expects action_dim=10 (based on the Conv1D weights), 
        # but the trajectory currently provides action_dim=2.
        expected_dim = 10
        actual_dim = batched_act.shape[-1]
        
        if actual_dim < expected_dim:
            # Pad the remaining dimensions with 0s: [1, 1, 2] -> [1, 1, 10]
            batched_act = torch.nn.functional.pad(batched_act, (0, expected_dim - actual_dim))
            
            # Note: If your actions are actually discrete and need ONE-HOT encoding 
            # instead of padding, comment out the pad above and uncomment this:
            # batched_act = torch.nn.functional.one_hot(action.long(), num_classes=expected_dim).unsqueeze(0).float()
        # --------------------------

        act_emb = model.action_encoder(batched_act)
        
        # 3. Predictor Path (mirrors JEPA.predict logic)
        preds = model.predictor(emb, act_emb)
        
        # Apply the final pred_proj mapping
        preds = rearrange(preds, "b t d -> (b t) d")
        preds = model.pred_proj(preds)
        preds = rearrange(preds, "(b t) d -> b t d", b=1)
            
        return preds.sum()
        
    else:
        raise ValueError(f"Unknown target_module: {target_module}")


def pixel_centroid(
    model,
    frame: torch.Tensor,   # (C, H, W) normalised, on device
    target_module: str = "encoder",
    action: torch.Tensor = None
) -> torch.Tensor:
    """
    Raw centroid in pixel space: ∇_x sum(module output).
    Returns (C, H, W) gradient tensor (on CPU).
    """
    x = frame.unsqueeze(0).detach().requires_grad_(True)   # (1, C, H, W)
    score = get_model_score(model, x, target_module, action)
    grad = torch.autograd.grad(score, x)[0]                # (1, C, H, W)
    return grad.squeeze(0).detach().cpu()


def local_centroid(
    model,
    frame: torch.Tensor,   # (C, H, W) normalised, on device
    target_module: str = "encoder",
    action: torch.Tensor = None,
    n_smooth: int = 50,
    noise_std: float = 0.05,
) -> torch.Tensor:
    """
    Local centroid (SmoothGrad of the pixel centroid).

    noise_std is expressed as a fraction of the [0,1] pixel range, then
    rescaled to ImageNet-normalised space per channel.  Defaults tuned for
    publication: n_smooth=50 (stable average), noise_std=0.10 (smooth without
    over-blurring fine structure).
    Returns (C, H, W) averaged gradient tensor (on CPU).
    """
    # noise_std=0.05 (5 % of [0,1] range): tighter than 0.10 to preserve fine
    # spatial structure while still smoothing gradient noise.
    std_norm = (noise_std / _IMAGENET_STD.to(frame.device))[:, None, None]

    grad_sum = torch.zeros_like(frame, device="cpu")
    for _ in range(n_smooth):
        noise = torch.randn_like(frame) * std_norm
        x = (frame + noise).unsqueeze(0).detach().requires_grad_(True)
        score = get_model_score(model, x, target_module, action)
        grad = torch.autograd.grad(score, x)[0]
        grad_sum += grad.squeeze(0).detach().cpu()

    return grad_sum / n_smooth


def integrated_gradients(
    model,
    frame: torch.Tensor,         # (C, H, W) normalised, on device
    target_module: str = "encoder",
    action: torch.Tensor = None,
    n_steps: int = 100,
    baseline: torch.Tensor = None,  # (C, H, W) normalised, or None → uses ig_baseline
    ig_baseline: str = "black",     # "black" (pixel=0) or "mean" (ImageNet mean)
) -> torch.Tensor:
    """
    Integrated Gradients: IG(x) = (x − x') ⊙ (1/N) Σ_{k=0}^{N} ∇f(x' + k/N·(x−x'))

    Baseline choices:
      "black" — all-zero pixel image; in normalised space: −mean/std per channel.
                 Semantically: "absence of any visual content."
      "mean"  — ImageNet mean image; in normalised space: 0 per channel.
                 Semantically: "average, uninformative image."
    Uses the trapezoidal rule with n_steps+1 equally spaced alpha values.
    n_steps=100 is a good default for publication quality (50 can under-estimate
    attributions in high-curvature regions; >200 rarely changes results).
    Returns (C, H, W) attribution tensor (on CPU).
    """
    if baseline is None:
        if ig_baseline == "mean":
            # ImageNet mean image → normalised representation is all zeros
            baseline = torch.zeros_like(frame)
        else:
            # Black image (pixel = 0 in [0,1]) in ImageNet-normalised space
            baseline = (-_IMAGENET_MEAN / _IMAGENET_STD)[:, None, None].to(frame.device)
            baseline = baseline.expand_as(frame).contiguous()

    delta = frame - baseline           # (C, H, W)
    alphas = torch.linspace(0, 1, n_steps + 1, device=frame.device)

    grad_sum = torch.zeros_like(frame, device="cpu")
    for i, alpha in enumerate(alphas):
        interp = (baseline + alpha * delta).unsqueeze(0).detach().requires_grad_(True)
        score = get_model_score(model, interp, target_module, action)
        grad = torch.autograd.grad(score, interp)[0]
        # Trapezoidal weights: 0.5 for endpoints, 1.0 for interior
        weight = 0.5 if (i == 0 or i == n_steps) else 1.0
        grad_sum += weight * grad.squeeze(0).detach().cpu()

    avg_grad = grad_sum / n_steps      # trapezoidal integral divided by N
    ig = delta.cpu() * avg_grad        # element-wise attribution
    return ig


def gradcam(
    model,
    frame: torch.Tensor,           # (C, H, W) normalised, on device
    target_module: str = "encoder",
    action: torch.Tensor = None,
    layer_idx: int = -1,           # ViT encoder layer; -1 = last
    img_size: int = 224,
    patch_size: int = 0,           # 0 = auto-detect from model config
) -> np.ndarray:
    """
    GradCAM on the spatial patch tokens of a ViT encoder block.

    α_k = (1/HW) Σ_{i,j} ∂score/∂A_k[i,j]   (global-avg-pool of gradients)
    CAM  = ReLU( Σ_k α_k · A_k )              (weighted activation sum)

    Returns (H, W) heatmap normalised to [0, 1], upsampled from patch-grid
    resolution via bilinear interpolation.  Only supports target_module in
    {"encoder", "predictor"}; raises ValueError for hook-based modules.
    """
    if target_module not in ("encoder", "predictor"):
        raise ValueError(
            f"GradCAM only supports 'encoder' / 'predictor', not '{target_module}'"
        )

    if patch_size == 0:
        patch_size = model.encoder.config.patch_size

    enc_layers = model.encoder.encoder.layer
    idx = layer_idx if layer_idx >= 0 else len(enc_layers) + layer_idx

    captured = {}

    def fwd_hook(module, input, output):
        act = output[0] if isinstance(output, tuple) else output
        act.retain_grad()
        captured["A"] = act

    h = enc_layers[idx].register_forward_hook(fwd_hook)

    try:
        x = frame.unsqueeze(0)   # (1, C, H, W) — no detach; graph flows through A

        out = model.encoder(x, interpolate_pos_encoding=True)
        pixels_emb = out.last_hidden_state[:, 0]
        emb = model.projector(pixels_emb).unsqueeze(1)   # (1, 1, D)

        if target_module == "encoder":
            score = emb.sum()
        else:
            if action is None:
                raise ValueError("Predictor requires an action.")
            batched_act = action.unsqueeze(0).unsqueeze(0).float()
            expected_dim = 10
            if batched_act.shape[-1] < expected_dim:
                batched_act = torch.nn.functional.pad(
                    batched_act, (0, expected_dim - batched_act.shape[-1])
                )
            act_emb = model.action_encoder(batched_act)
            preds   = model.predictor(emb, act_emb)
            preds   = rearrange(preds, "b t d -> (b t) d")
            score   = model.pred_proj(preds).sum()

        model.zero_grad()
        score.backward()

    finally:
        h.remove()

    A = captured["A"]           # (1, N_tokens, D)
    G = A.grad                  # (1, N_tokens, D)

    # Spatial patch tokens only (exclude CLS at index 0)
    A_s = A[0, 1:, :].detach()  # (N_patches, D)
    G_s = G[0, 1:, :].detach()  # (N_patches, D)

    alpha = G_s.mean(dim=0)                # (D,)  global-avg-pool over spatial
    cam   = (A_s * alpha).sum(dim=-1)     # (N_patches,) — signed; ReLU omitted
    # ReLU is deliberately absent: for ViTs the CLS-token gradient back through
    # global attention produces predominantly negative channel weights, so ReLU
    # would zero the entire map.  Min-max normalisation below handles the sign.

    H_p = W_p = img_size // patch_size
    cam = cam.reshape(H_p, W_p).unsqueeze(0).unsqueeze(0).cpu()   # (1, 1, H_p, W_p)
    cam = torch.nn.functional.interpolate(
        cam, size=(img_size, img_size), mode="bilinear", align_corners=False
    ).squeeze().numpy()          # (H, W)

    lo, hi = cam.min(), cam.max()
    if hi > lo:
        cam = (cam - lo) / (hi - lo)
    return cam


def saliency_map(grad: torch.Tensor) -> np.ndarray:
    """
    Convert (C, H, W) gradient or attribution → (H, W) saliency in [0, 1].
    Takes the L2 norm across channels (handles signed IG attributions correctly),
    then min-max normalises.
    """
    s = grad.norm(dim=0).numpy()   # (H, W)
    lo, hi = s.min(), s.max()
    if hi > lo:
        s = (s - lo) / (hi - lo)
    return s


# ---------------------------------------------------------------------------
# Quantitative metrics — Insertion / Deletion AUC
# ---------------------------------------------------------------------------

def _masked_embedding(model, frame, flat_order, n_reveal, baseline, H, W):
    """Return projector(CLS) embedding for frame with n_reveal pixels revealed."""
    f = baseline.expand(3, H, W).clone()
    if n_reveal > 0:
        idx = torch.as_tensor(flat_order[:n_reveal], device=frame.device)
        f.reshape(3, -1)[:, idx] = frame.reshape(3, -1)[:, idx]
    with torch.no_grad():
        out = model.encoder(f.unsqueeze(0), interpolate_pos_encoding=True)
        return model.projector(out.last_hidden_state[:, 0])   # (1, D)


def compute_insertion_deletion_auc(
    model,
    frame: torch.Tensor,   # (C, H, W) normalised, on device
    saliency: np.ndarray,  # (H, W) in [0, 1]
    n_steps: int = 50,
    ig_baseline: str = "black",
) -> dict:
    """
    Faithfulness metric via insertion / deletion curves.

    Score = cosine similarity between the masked-frame encoder embedding and
    the original embedding.  Insertion progressively reveals the top-saliency
    pixels from a blank baseline; deletion progressively removes them from the
    original.

    Returns a dict with keys:
      insertion_auc, deletion_auc  — scalar floats
      insertion_curve, deletion_curve, fractions  — lists for plotting
    """
    H, W = saliency.shape

    if ig_baseline == "mean":
        baseline = torch.zeros(3, 1, 1, device=frame.device)
    else:
        baseline = ((-_IMAGENET_MEAN / _IMAGENET_STD)[:, None, None]).to(frame.device)

    # Rank pixels highest-saliency first (flat indices)
    flat_order = np.argsort(saliency.flatten())[::-1].copy()

    # Original embedding (score at full reveal = 1.0 by definition)
    with torch.no_grad():
        out_orig = model.encoder(frame.unsqueeze(0), interpolate_pos_encoding=True)
        emb_orig = model.projector(out_orig.last_hidden_state[:, 0])  # (1, D)

    fractions = np.linspace(0, 1, n_steps + 1)
    ins_scores, del_scores = [], []

    for frac in fractions:
        n = int(frac * H * W)

        # Insertion: reveal top-n pixels from baseline
        emb_ins = _masked_embedding(model, frame, flat_order, n, baseline, H, W)
        ins_scores.append(F.cosine_similarity(emb_ins, emb_orig).item())

        # Deletion: mask top-n pixels from original (replace with baseline)
        inv_order = flat_order[::-1].copy()        # reveal least-salient first
        n_keep    = H * W - n                      # pixels that remain
        emb_del   = _masked_embedding(model, frame, inv_order, n_keep, baseline, H, W)
        del_scores.append(F.cosine_similarity(emb_del, emb_orig).item())

    return {
        "insertion_auc":   float(np.trapezoid(ins_scores, fractions)),
        "deletion_auc":    float(np.trapezoid(del_scores, fractions)),
        "insertion_curve": ins_scores,
        "deletion_curve":  del_scores,
        "fractions":       fractions.tolist(),
    }


def save_metrics_figure(
    metrics_by_method: dict,   # {method_label: {"insertion_curve": [...], "deletion_curve": [...], "fractions": [...]}}
    out_path: Path,
    fmt: str,
):
    """
    Plot mean ± std insertion and deletion curves for all methods on two subplots.
    metrics_by_method values are lists of per-frame result dicts from
    compute_insertion_deletion_auc.
    """
    fig, (ax_ins, ax_del) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    colors = plt.cm.tab10.colors
    for i, (label, frame_results) in enumerate(metrics_by_method.items()):
        if not frame_results:
            continue
        fracs = np.array(frame_results[0]["fractions"])
        ins   = np.array([r["insertion_curve"]  for r in frame_results])  # (N_frames, steps)
        dlt   = np.array([r["deletion_curve"]   for r in frame_results])

        c = colors[i % len(colors)]
        auc_ins = np.mean([r["insertion_auc"] for r in frame_results])
        auc_del = np.mean([r["deletion_auc"]  for r in frame_results])

        for ax, arr, auc, title in [
            (ax_ins, ins, auc_ins, "Insertion"),
            (ax_del, dlt, auc_del, "Deletion"),
        ]:
            mean, std = arr.mean(0), arr.std(0)
            ax.plot(fracs, mean, color=c, label=f"{label} (AUC={auc:.3f})")
            ax.fill_between(fracs, mean - std, mean + std, color=c, alpha=0.15)

    for ax, title, ylabel in [
        (ax_ins, "Insertion", "Cos-sim to original embedding"),
        (ax_del, "Deletion",  "Cos-sim to original embedding"),
    ]:
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Fraction of pixels", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.legend(fontsize=7, loc="lower right" if title == "Insertion" else "upper right")
        ax.set_xlim(0, 1)
        ax.tick_params(labelsize=8)

    fig.savefig(out_path.with_suffix(f".{fmt}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def save_frame_figure(
    frame_rgb:   np.ndarray,         # (H, W, 3) uint8
    sal_raw:     np.ndarray,         # (H, W) float [0,1]
    sal_locals:  list,               # list of (H, W) — one per noise level
    noise_stds:  list,               # matching list of float
    sal_ig:      np.ndarray,         # (H, W) float [0,1]
    sal_gc:      np.ndarray | None,  # (H, W) float [0,1] or None
    frame_idx:   int,
    out_path:    Path,
    fmt:         str,
    cmap:        str = "hot",
):
    sals   = [sal_raw] + sal_locals + [sal_ig] + ([sal_gc] if sal_gc is not None else [])
    titles = (["Raw centroid"]
              + [f"Local (σ={s})" for s in noise_stds]
              + ["Integ. Gradients"]
              + (["GradCAM"] if sal_gc is not None else []))
    n_panels = 1 + len(sals)
    fig, axes = plt.subplots(1, n_panels, figsize=(3.2 * n_panels, 3.5), constrained_layout=True)

    axes[0].imshow(frame_rgb)
    axes[0].set_title(f"Input (t={frame_idx})", fontsize=8)
    axes[0].axis("off")

    for ax, sal, title in zip(axes[1:], sals, titles):
        im = ax.imshow(sal, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=6)

    fig.savefig(out_path.with_suffix(f".{fmt}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_four_frame_strip(
    images: list,
    time_indices: list,
    out_path: Path,
    fmt: str,
    cmap: str = "hot",
    is_rgb: bool = False
):
    """
    Saves a 1x4 horizontal strip and each frame individually.
    Individual frames are written to <out_path>_frame_<t>.<fmt>.
    """
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)

    for i in range(4):
        if is_rgb:
            axes[i].imshow(images[i])
        else:
            axes[i].imshow(images[i], cmap=cmap, vmin=0, vmax=1)
        axes[i].axis("off")

    p = out_path.with_suffix(f".{fmt}")
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)

    for i, (img, t) in enumerate(zip(images, time_indices)):
        fig_f, ax_f = plt.subplots(1, 1, figsize=(3, 3), constrained_layout=True)
        if is_rgb:
            ax_f.imshow(img)
        else:
            ax_f.imshow(img, cmap=cmap, vmin=0, vmax=1)
        ax_f.axis("off")
        fp = out_path.parent / f"{out_path.stem}_frame_{t}.{fmt}"
        fig_f.savefig(fp, dpi=200, bbox_inches="tight")
        plt.close(fig_f)


def save_animation(
    frames_rgb:      np.ndarray,         # (T, H, W, 3) uint8
    saliency_raw:    np.ndarray,         # (T, H, W) float
    saliency_locals: list,               # list of (T, H, W) — one per noise level
    noise_stds:      list,               # matching list of float
    saliency_ig:     np.ndarray,         # (T, H, W) float
    saliency_gc:     np.ndarray | None,  # (T, H, W) float or None
    out_path: Path,
    fps: int = 8,
    fmt: str = "mp4",
    cmap: str = "hot",
):
    from matplotlib import animation

    T = len(frames_rgb)
    maps   = ([saliency_raw]
              + saliency_locals
              + [saliency_ig]
              + ([saliency_gc] if saliency_gc is not None else []))
    titles = (["Raw centroid"]
              + [f"Local (σ={s})" for s in noise_stds]
              + ["Integ. Gradients"]
              + (["GradCAM"] if saliency_gc is not None else []))
    n = 1 + len(maps)

    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.5), constrained_layout=True)
    im0 = axes[0].imshow(frames_rgb[0]); axes[0].axis("off"); axes[0].set_title("Input", fontsize=8)
    ims = []
    for ax, m, ttl in zip(axes[1:], maps, titles):
        im = ax.imshow(m[0], cmap=cmap, vmin=0, vmax=1); ax.axis("off"); ax.set_title(ttl, fontsize=8)
        ims.append(im)
    sup = fig.suptitle("t = 0", fontsize=9)

    def update(t):
        im0.set_data(frames_rgb[t])
        for im, m in zip(ims, maps):
            im.set_data(m[t])
        sup.set_text(f"t = {t}")
        return [im0] + ims + [sup]

    anim = animation.FuncAnimation(fig, update, frames=T, blit=True, interval=1000 // fps)

    if fmt != "gif" and animation.FFMpegWriter.isAvailable():
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        anim.save(out_path, writer=writer, dpi=120)
    else:
        gif_path = out_path.with_suffix(".gif")
        if gif_path != out_path:
            print(f"  ffmpeg not available — saving as {gif_path}")
        anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=100)

    plt.close(fig)
    print(f"  saved animation → {out_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Pixel-space local centroid saliency maps.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", required=True,
                   help="Path to _object.ckpt (JEPA model pickle)")
    p.add_argument("--source", required=True,
                   help="HDF5 dataset name or path to .pt/.npy pixel file")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--device", default=None)

    # Added "encoder_layer4_map" to the list of allowed/default modules to track
    p.add_argument("--modules", nargs="+", default=["encoder", "predictor", "encoder_layer7_map"],
                   help="Which components of the architecture to compute centroids for")

    p.add_argument("--n-frames", type=int, default=20,
                   help="Number of frames to sample uniformly from the trajectory")
    p.add_argument("--frame-indices", nargs="+", type=int, default=None,
                   help="Explicit frame indices to use (overrides --n-frames)")
    p.add_argument("--n-smooth", type=int, default=50,
                   help="Number of noisy samples per noise level for local centroid (SmoothGrad)")
    p.add_argument("--noise-stds", nargs="+", type=float, default=[0.025, 0.05, 0.10],
                   help="Noise std values (fraction of [0,1] pixel range) for local centroid comparison")
    p.add_argument("--metric-steps", type=int, default=50,
                   help="Number of steps for insertion/deletion AUC curves")
    p.add_argument("--n-ig-steps", type=int, default=100,
                   help="Number of interpolation steps for Integrated Gradients")
    p.add_argument("--ig-baseline", default="black", choices=["black", "mean"],
                   help="IG baseline: 'black' (all-zero pixel image) or 'mean' (ImageNet mean image)")
    p.add_argument("--gradcam-layer", type=int, default=-2,
                   help="ViT encoder layer index for GradCAM. Default -2 (second-to-last): "
                        "the final layer passes gradient only through the CLS token, so its "
                        "spatial patch gradients are zero and produce a black map.")
    p.add_argument("--patch-size", type=int, default=0,
                   help="ViT patch size in pixels (0 = auto-detect from model config)")
    p.add_argument("--cmap", default="hot",
                   help="Matplotlib colormap for saliency visualisation")
    p.add_argument("--animate", action="store_true",
                   help="Produce an animation over the sampled frames")
    p.add_argument("--anim-fmt", default="mp4", choices=["mp4", "gif"])
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--output", default="exp6_pixel_saliency",
                   help="Output directory base name")
    p.add_argument("--fmt", default="pdf", choices=["pdf", "png", "svg"])
    return p.parse_args()


def main():
    args = parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {args.device}")

    print(f"Loading model from {args.checkpoint}")
    model = load_model(args.checkpoint, args.device)
    model.eval()

    print(f"Loading trajectory: source={args.source!r}, episode={args.episode}")
    traj = load_trajectory(args.source, args.episode, args.img_size, args.device)
    pixels = traj["pixels"]   # (T, C, H, W) normalised, on device
    
    # Safely extract actions if they exist in the trajectory data
    actions = traj.get("actions", None)
    
    T = pixels.shape[0]

    if args.frame_indices:
        indices = [i for i in args.frame_indices if 0 <= i < T]
    else:
        indices = np.linspace(0, T - 1, min(args.n_frames, T), dtype=int).tolist()
    
    print(f"Sampling {len(indices)} frames...")

    # For RGB visualisation (undo ImageNet normalisation)
    pixels_cpu = pixels.cpu()
    rgb_all = frames_to_rgb(pixels_cpu)   # (T, H, W, 3) uint8

    # Loop over all requested modules (encoder, predictor, etc.)
    for module_name in args.modules:
        print(f"\n{'='*50}\nProcessing module: {module_name.upper()}\n{'='*50}")
        
        # Append the module name to output dir so we don't overwrite
        out_dir = Path(f"{args.output}_{module_name}")
        sal_dir = out_dir / "saliency"
        sal_dir.mkdir(parents=True, exist_ok=True)

        # GradCAM is only defined for encoder/predictor, not hook-based modules
        use_gradcam  = module_name in ("encoder", "predictor")
        noise_stds   = args.noise_stds

        # Accumulators: local centroids keyed by noise_std
        raw_sals                     = []
        local_sals_by_noise: dict    = {s: [] for s in noise_stds}
        ig_sals                      = []
        gc_sals                      = []

        for t in tqdm(indices, desc=f"computing {module_name} saliency"):
            frame    = pixels[t]
            action_t = actions[t].to(args.device) if actions is not None else None

            raw_grad = pixel_centroid(model, frame, target_module=module_name, action=action_t)
            ig_attr  = integrated_gradients(model, frame,
                                            target_module=module_name,
                                            action=action_t,
                                            n_steps=args.n_ig_steps,
                                            ig_baseline=args.ig_baseline)
            gc_map   = None
            if use_gradcam:
                gc_map = gradcam(model, frame,
                                 target_module=module_name,
                                 action=action_t,
                                 layer_idx=args.gradcam_layer,
                                 img_size=args.img_size,
                                 patch_size=args.patch_size)

            sal_r = saliency_map(raw_grad)
            sal_g = saliency_map(ig_attr)
            raw_sals.append(sal_r)
            ig_sals.append(sal_g)
            if use_gradcam:
                gc_sals.append(gc_map)

            sal_locals_t = []
            for ns in noise_stds:
                lg = local_centroid(model, frame,
                                    target_module=module_name,
                                    action=action_t,
                                    n_smooth=args.n_smooth,
                                    noise_std=ns)
                sl = saliency_map(lg)
                local_sals_by_noise[ns].append(sl)
                sal_locals_t.append(sl)

            save_frame_figure(
                rgb_all[t], sal_r, sal_locals_t, noise_stds, sal_g,
                gc_map, t,
                sal_dir / f"frame_{t:04d}", args.fmt,
                cmap=args.cmap,
            )

        # ---- 4-frame strips ------------------------------------------------
        if len(indices) >= 4:
            sel_idx = np.linspace(0, len(indices) - 1, 4, dtype=int)
            sel_t   = [indices[i] for i in sel_idx]

            save_four_frame_strip(
                [rgb_all[t] for t in sel_t], sel_t, out_dir / "four_frames_input", args.fmt, is_rgb=True
            )
            save_four_frame_strip(
                [raw_sals[i] for i in sel_idx], sel_t, out_dir / "four_frames_raw_centroid", args.fmt, cmap=args.cmap
            )
            for ns in noise_stds:
                tag = str(ns).replace(".", "p")
                save_four_frame_strip(
                    [local_sals_by_noise[ns][i] for i in sel_idx], sel_t,
                    out_dir / f"four_frames_local_noise{tag}", args.fmt, cmap=args.cmap
                )
            save_four_frame_strip(
                [ig_sals[i] for i in sel_idx], sel_t, out_dir / "four_frames_ig", args.fmt, cmap=args.cmap
            )
            if use_gradcam:
                save_four_frame_strip(
                    [gc_sals[i] for i in sel_idx], sel_t, out_dir / "four_frames_gradcam", args.fmt, cmap=args.cmap
                )
            print(f"  saved 4-frame strips → {out_dir}/")

        # ---- Save tensors --------------------------------------------------
        raw_tensor = torch.from_numpy(np.stack(raw_sals, axis=0))   # (N, H, W)
        ig_tensor  = torch.from_numpy(np.stack(ig_sals,  axis=0))
        save_dict  = {"indices": indices, "saliency": raw_tensor, "ig_saliency": ig_tensor}
        for ns in noise_stds:
            tag = str(ns).replace(".", "p")
            save_dict[f"local_saliency_noise{tag}"] = torch.from_numpy(
                np.stack(local_sals_by_noise[ns], axis=0)
            )
        if use_gradcam:
            gc_tensor = torch.from_numpy(np.stack(gc_sals, axis=0))
            save_dict["gradcam_saliency"] = gc_tensor
        torch.save(save_dict, out_dir / "saliency.pt")
        print(f"  saved tensors → {out_dir / 'saliency.pt'}")

        # ---- Insertion / Deletion AUC --------------------------------------
        print(f"  computing insertion/deletion metrics ({args.metric_steps} steps × {len(indices)} frames)...")
        metrics_by_method: dict = {}

        # Raw centroid
        metrics_by_method["raw_centroid"] = [
            compute_insertion_deletion_auc(model, pixels[t], raw_sals[i],
                                           n_steps=args.metric_steps,
                                           ig_baseline=args.ig_baseline)
            for i, t in enumerate(indices)
        ]
        # Local centroids per noise level
        for ns in noise_stds:
            metrics_by_method[f"local_noise{ns}"] = [
                compute_insertion_deletion_auc(model, pixels[t], local_sals_by_noise[ns][i],
                                               n_steps=args.metric_steps,
                                               ig_baseline=args.ig_baseline)
                for i, t in enumerate(indices)
            ]
        # IG
        metrics_by_method["ig"] = [
            compute_insertion_deletion_auc(model, pixels[t], ig_sals[i],
                                           n_steps=args.metric_steps,
                                           ig_baseline=args.ig_baseline)
            for i, t in enumerate(indices)
        ]
        # GradCAM
        if use_gradcam:
            metrics_by_method["gradcam"] = [
                compute_insertion_deletion_auc(model, pixels[t], gc_sals[i],
                                               n_steps=args.metric_steps,
                                               ig_baseline=args.ig_baseline)
                for i, t in enumerate(indices)
            ]

        # Aggregate and save JSON
        summary = {}
        for method, results in metrics_by_method.items():
            ins_aucs = [r["insertion_auc"] for r in results]
            del_aucs = [r["deletion_auc"]  for r in results]
            summary[method] = {
                "insertion_auc_mean": float(np.mean(ins_aucs)),
                "insertion_auc_std":  float(np.std(ins_aucs)),
                "deletion_auc_mean":  float(np.mean(del_aucs)),
                "deletion_auc_std":   float(np.std(del_aucs)),
            }
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  saved metrics → {out_dir / 'metrics.json'}")

        # Print table
        print(f"\n  {'Method':<25}  {'Ins AUC':>10}  {'Del AUC':>10}")
        print(f"  {'-'*25}  {'-'*10}  {'-'*10}")
        for method, s in summary.items():
            print(f"  {method:<25}  {s['insertion_auc_mean']:>8.4f}    {s['deletion_auc_mean']:>8.4f}")

        # Save curve figure
        save_metrics_figure(metrics_by_method, out_dir / "metrics_curves", args.fmt)
        print(f"  saved curve figure → {out_dir}/metrics_curves.{args.fmt}")

        # ---- Animation (optional) ------------------------------------------
        if args.animate:
            frames_rgb_sel   = rgb_all[indices]
            local_arrs       = [np.stack(local_sals_by_noise[ns], axis=0) for ns in noise_stds]
            anim_path        = out_dir / f"saliency_video.{args.anim_fmt}"
            save_animation(
                frames_rgb_sel, raw_tensor.numpy(), local_arrs, noise_stds,
                ig_tensor.numpy(),
                gc_tensor.numpy() if use_gradcam else None,
                anim_path, fps=args.fps, fmt=args.anim_fmt, cmap=args.cmap,
            )

        print(f"Finished {module_name}. Outputs in {out_dir}/")

    print("\nAll modules processed.")


if __name__ == "__main__":
    main()