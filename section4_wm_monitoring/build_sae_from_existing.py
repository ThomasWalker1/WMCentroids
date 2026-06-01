"""build_sae_from_existing.py

Fast path: load an existing feature_dicts.pt (which contains train_matrix per
layer), train TopK SAEs on the already-preprocessed PCA-projected data, and
save a new feature_dicts_sae.pt with the same structure plus sae_centroid and
sae_activation keys.

No model loading, no image forward-passes — SAE fitting only.

Usage:
    python build_sae_from_existing.py --task pusht
    python build_sae_from_existing.py --task tworoom
"""

import argparse
import os
from pathlib import Path

# Limit parallel threads BEFORE importing numpy/sklearn/torch to prevent
# the MiniBatchDictionaryLearning n_jobs=-1 objects from spawning hundreds
# of worker processes during pickle deserialization.
for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "4"

import numpy as np
import torch

os.environ.setdefault("STABLEWM_HOME", str(Path.home() / ".stable-wm"))


def main():
    parser = argparse.ArgumentParser()
    # task = subdirectory under STABLEWM_HOME that holds feature_dicts.pt
    # eval_dataset_name = subdirectory the eval script uses (may differ, e.g. pusht_expert_train)
    parser.add_argument("--task", choices=["pusht", "tworoom", "pusht_expert_train"], required=True)
    parser.add_argument("--sae-n-features", type=int, default=256)
    parser.add_argument("--sae-k", type=int, default=4)
    parser.add_argument("--sae-epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from sae import fit_sae_pipeline

    home = Path(os.environ["STABLEWM_HOME"])
    src_path = home / args.task / "feature_dicts.pt"
    dst_path = home / args.task / "feature_dicts_sae.pt"

    print(f"Loading {src_path}", flush=True)
    payload = torch.load(src_path, map_location="cpu", weights_only=False)
    meta = payload.get("meta", {})
    L = meta.get("n_enc_layers", len(payload["centroid"]))
    print(f"  n_enc_layers={L}  n_collected={meta.get('n_collected', '?')}", flush=True)

    # Disable parallelism in already-loaded sklearn objects
    for rep in ("centroid", "activation"):
        for pipe in payload.get(rep, []):
            dl = pipe.get("dict_learner")
            if dl is not None:
                dl.n_jobs = 1

    sae_centroid_pipes = []
    sae_activation_pipes = []

    for rep_name, pipes, sae_pipes in [
        ("centroid",   payload["centroid"],   sae_centroid_pipes),
        ("activation", payload["activation"], sae_activation_pipes),
    ]:
        print(f"\n{'='*60}")
        print(f"Training SAE on {rep_name} (n_features={args.sae_n_features}, k={args.sae_k})")
        print(f"{'='*60}")
        for l, pipe in enumerate(pipes):
            mat = pipe["train_matrix"]  # (N, D) L2-normalised
            print(f"\n  L{l:2d}  train_matrix shape={mat.shape}", flush=True)
            sae_pipe = fit_sae_pipeline(
                mat,
                pipe["scaler"],
                pipe["pca"],
                n_features=args.sae_n_features,
                k=args.sae_k,
                n_epochs=args.sae_epochs,
                seed=args.seed,
                verbose=True,
            )
            sae_pipes.append(sae_pipe)
            print(f"  L{l:2d}  done.")

    # Save as new file (original feature_dicts.pt unchanged)
    new_payload = dict(payload)
    new_payload["sae_centroid"] = sae_centroid_pipes
    new_payload["sae_activation"] = sae_activation_pipes
    new_payload["meta"] = dict(meta)
    new_payload["meta"]["use_sae"] = True
    new_payload["meta"]["sae_n_features"] = args.sae_n_features
    new_payload["meta"]["sae_k"] = args.sae_k

    torch.save(new_payload, dst_path)
    print(f"\nSaved to {dst_path}")

    # Quick sanity check
    from sae import sae_encode_from_pipeline, sae_code_cosine
    pipe0 = sae_centroid_pipes[0]
    mat0 = payload["centroid"][0]["train_matrix"]
    code_a = sae_encode_from_pipeline(pipe0, mat0[0])
    code_b = sae_encode_from_pipeline(pipe0, mat0[1])
    cos = sae_code_cosine(code_a, code_b)
    nnz = int((code_a > 0).sum())
    print(f"Sanity: L0 centroid code nnz={nnz}/{args.sae_n_features}  cos(sample0,sample1)={cos:.4f}")


if __name__ == "__main__":
    main()
