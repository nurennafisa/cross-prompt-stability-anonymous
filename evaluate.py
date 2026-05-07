"""Unified evaluation for paper-supported model types.

Supported --model_type values:
  prism   PRISM checkpoints from train.py: task_only, naive_mse, full_stability.
  medsam  MedSAM zero-shot cross-architecture sanity check. PIES is N/A.

No SAM-Med3D evaluator is included here because it is not a reported paper
model in the provided manuscript artifact.
"""

from __future__ import annotations

import argparse
import random
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import dice_np, nsd_np, pibs_np, pies_np, pims_np
from utils import (
    add_repo_paths,
    build_prism_model,
    case_id_from_path,
    decode_with_prompt,
    get_prism_dataloader,
    get_prompt_types,
    load_prism_checkpoint,
    normalize_batch_shape,
    safe_mean,
    set_seed,
    unpack_batch,
)


def load_medsam(args):
    """Load official MedSAM/Segment Anything ViT-B checkpoint for zero-shot evaluation."""
    try:
        from segment_anything import sam_model_registry
    except ImportError as exc:
        raise ImportError(
            "MedSAM evaluation requires segment-anything. Install it with:\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything.git"
        ) from exc

    model = sam_model_registry["vit_b"](checkpoint=args.checkpoint)
    print(f"[MedSAM] loaded: {args.checkpoint}")
    print("[MedSAM] PIES is reported as N/A: no comparable 3D decoder bottleneck feature.")
    return model.to(args.device).eval()


def decode_prism_to_numpy(model, image_embedding, feature_list, label, prompt_type, device):
    import torch

    mask, emb = decode_with_prompt(model, image_embedding, feature_list, label, prompt_type, device)
    if mask is None:
        return None, None
    pred_np = torch.sigmoid(mask).detach().cpu().numpy().squeeze().astype(np.float32)
    emb_np = emb.detach().cpu().numpy() if emb is not None else None
    return pred_np, emb_np


def decode_medsam(model, image_np, label, ptype, device):
    """MedSAM 2D slice-by-slice inference using prompt-type-specific boxes.

    MedSAM accepts boxes, so point/scribble prompt families are mapped to
    different boxes derived from the same target. PIES returns None by design.
    """
    import torch

    try:
        from segment_anything.utils.transforms import ResizeLongestSide
    except ImportError as exc:
        raise ImportError(
            "MedSAM evaluation requires segment-anything. Install it with:\n"
            "  pip install git+https://github.com/facebookresearch/segment-anything.git"
        ) from exc

    label_np = label.detach().cpu().numpy().squeeze()
    D, H, W = label_np.shape
    foreground_slices = np.where(label_np.sum(axis=(1, 2)) > 0)[0]
    if len(foreground_slices) == 0:
        return None, None

    transform = ResizeLongestSide(1024)
    mask_3d = np.zeros((D, H, W), dtype=np.float32)
    dilation = 15 if ptype in ("point_jitter15", "box_dil15", "scribble_sparse60") else 0

    for z in foreground_slices:
        lbl_2d = label_np[z]
        img_2d = image_np[z]
        ys_all, xs_all = np.where(lbl_2d > 0)
        if len(ys_all) == 0:
            continue

        if ptype in ("point", "point_jitter15"):
            idx = random.randint(0, len(ys_all) - 1)
            cy, cx = int(ys_all[idx]), int(xs_all[idx])
            if ptype == "point_jitter15":
                cx = int(np.clip(cx + np.random.randint(-15, 16), 0, W - 1))
                cy = int(np.clip(cy + np.random.randint(-15, 16), 0, H - 1))
            crop = 32
            x0 = max(0, cx - crop)
            y0 = max(0, cy - crop)
            x1 = min(W - 1, cx + crop)
            y1 = min(H - 1, cy + crop)

        elif ptype in ("box", "box_dil15"):
            x0 = max(0, int(xs_all.min()) - dilation)
            y0 = max(0, int(ys_all.min()) - dilation)
            x1 = min(W - 1, int(xs_all.max()) + dilation)
            y1 = min(H - 1, int(ys_all.max()) + dilation)

        elif ptype in ("scribble", "scribble_sparse60"):
            density = 0.60 if ptype == "scribble_sparse60" else 1.0
            k = max(1, int(len(ys_all) * density))
            idx = np.random.choice(len(ys_all), k, replace=False)
            xs_sub = xs_all[idx]
            ys_sub = ys_all[idx]
            x0 = max(0, int(xs_sub.min()) - dilation)
            y0 = max(0, int(ys_sub.min()) - dilation)
            x1 = min(W - 1, int(xs_sub.max()) + dilation)
            y1 = min(H - 1, int(ys_sub.max()) + dilation)
        else:
            raise ValueError(f"Unknown prompt type: {ptype}")

        if x0 >= x1:
            x1 = min(W - 1, x0 + 1)
        if y0 >= y1:
            y1 = min(H - 1, y0 + 1)

        bbox_np = np.array([[x0, y0, x1, y1]], dtype=np.float32)
        img_f = img_2d.astype(np.float32)
        img_f = (img_f - img_f.min()) / (img_f.max() - img_f.min() + 1e-8)
        img_u8 = (img_f * 255).astype(np.uint8)
        rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)

        input_img = transform.apply_image(rgb)
        input_tensor = torch.as_tensor(input_img, dtype=torch.float32, device=device).permute(2, 0, 1)[None]
        original_size = rgb.shape[:2]
        input_size = tuple(input_tensor.shape[-2:])
        box_1024 = transform.apply_boxes(bbox_np, original_size)
        box_tensor = torch.as_tensor(box_1024, dtype=torch.float32, device=device)

        with torch.no_grad():
            img_emb = model.image_encoder(input_tensor)
            sparse_emb, dense_emb = model.prompt_encoder(points=None, boxes=box_tensor, masks=None)
            low_res, _ = model.mask_decoder(
                image_embeddings=img_emb,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
            )
            mask_2d = model.postprocess_masks(low_res, input_size, original_size)

        mask_2d = (torch.sigmoid(mask_2d[0, 0]) > 0.5).cpu().numpy().astype(np.float32)
        mask_3d[z] = mask_2d

    return mask_3d, None


def evaluate(args):
    import torch

    set_seed(args.seed)
    add_repo_paths(args.prism_dir, args.prism_nn_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    qual_dir = out_dir / "qualitative"
    if args.save_qualitative:
        qual_dir.mkdir(exist_ok=True)

    prompt_types = get_prompt_types(args.prompt_set)
    print("=" * 72)
    print(f"Model type   : {args.model_type}")
    print(f"Variant      : {args.model_variant}")
    print(f"Checkpoint   : {args.checkpoint}")
    print(f"Dataset      : {args.data}")
    print(f"Prompt set   : {args.prompt_set} -> {prompt_types}")
    print(f"Device       : {args.device}")
    print("=" * 72)

    # Load PRISM-compatible dataloader before MedSAM import to avoid src-package collisions.
    loader = get_prism_dataloader(
        args.data, args.data_dir, args.split, args.image_size, args.num_workers, args.max_cases
    )

    if args.model_type == "prism":
        model = build_prism_model(
            args.device,
            args.image_size,
            args.prism_dir,
            pretrained_checkpoint=None,
            split="test",
        )
        model = load_prism_checkpoint(model, args.checkpoint, args.device)
    elif args.model_type == "medsam":
        model = load_medsam(args)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    case_rows = []
    summary_rows = []

    for case_idx, batch in enumerate(loader):
        random.seed(args.seed + case_idx)
        np.random.seed(args.seed + case_idx)
        torch.manual_seed(args.seed + case_idx)

        image, label, image_path, _ = unpack_batch(batch)
        image, label = normalize_batch_shape(image, label)
        image = image.to(args.device).float()
        label = label.to(args.device).float()

        case_id = case_id_from_path(image_path, case_idx)
        image_np = image.detach().cpu().numpy().squeeze()
        label_np = label.detach().cpu().numpy().squeeze()

        if label.sum() <= 0:
            print(f"  SKIP {case_id}: empty label")
            continue

        with torch.no_grad():
            if args.model_type == "prism":
                image_embedding, feature_list = model.image_encoder(image)
            else:
                image_embedding, feature_list = None, None

        preds, embeds = {}, {}
        dice_by_prompt, nsd_by_prompt = {}, {}

        for pt in prompt_types:
            try:
                with torch.no_grad():
                    if args.model_type == "prism":
                        pred_np, embed_np = decode_prism_to_numpy(
                            model, image_embedding, feature_list, label, pt, args.device
                        )
                    else:
                        pred_np, embed_np = decode_medsam(model, image_np, label, pt, args.device)
            except Exception as exc:
                print(f"  ERROR {case_id}/{pt}: {exc}")
                continue

            if pred_np is None:
                continue

            preds[pt] = pred_np
            embeds[pt] = embed_np
            dice_by_prompt[pt] = dice_np(pred_np, label_np)
            nsd_by_prompt[pt] = nsd_np(pred_np, label_np, tolerance=args.nsd_tolerance)

        if len(preds) < 2:
            print(f"  SKIP {case_id}: fewer than 2 predictions")
            continue

        pair_rows = []
        for pi, pj in combinations(list(preds.keys()), 2):
            row = {
                "case_id": case_id,
                "dataset": args.data,
                "model_type": args.model_type,
                "model_variant": args.model_variant,
                "prompt_i": pi,
                "prompt_j": pj,
                "dice_i": round(dice_by_prompt[pi], 6),
                "dice_j": round(dice_by_prompt[pj], 6),
                "nsd_i": round(nsd_by_prompt[pi], 6) if not np.isnan(nsd_by_prompt[pi]) else float("nan"),
                "nsd_j": round(nsd_by_prompt[pj], 6) if not np.isnan(nsd_by_prompt[pj]) else float("nan"),
                "pims_ij": round(pims_np(preds[pi], preds[pj]), 6),
                "pibs_ij": round(pibs_np(preds[pi], preds[pj]), 6),
                "pies_ij": round(pies_np(embeds.get(pi), embeds.get(pj)), 6),
                "seed": args.seed,
            }
            pair_rows.append(row)
            case_rows.append(row)

        mean_dice = safe_mean(list(dice_by_prompt.values()))
        mean_nsd = safe_mean(list(nsd_by_prompt.values()))
        mean_pims = safe_mean([r["pims_ij"] for r in pair_rows])
        mean_pibs = safe_mean([r["pibs_ij"] for r in pair_rows])
        mean_pies = safe_mean([r["pies_ij"] for r in pair_rows])

        summary_rows.append({
            "case_id": case_id,
            "dataset": args.data,
            "model_type": args.model_type,
            "model_variant": args.model_variant,
            "mean_dice": round(mean_dice, 6),
            "mean_nsd": round(mean_nsd, 6) if not np.isnan(mean_nsd) else float("nan"),
            "mean_pims": round(mean_pims, 6),
            "mean_pibs": round(mean_pibs, 6),
            "mean_pies": round(mean_pies, 6) if not np.isnan(mean_pies) else float("nan"),
            "n_prompt_types": len(preds),
            "prompt_set": args.prompt_set,
            "prompt_types": ",".join(prompt_types),
        })

        pies_text = "N/A" if np.isnan(mean_pies) else f"{mean_pies:.4f}"
        print(
            f"  {case_id}: Dice={mean_dice:.4f} NSD={mean_nsd:.4f} "
            f"PIMS={mean_pims:.4f} PIBS={mean_pibs:.4f} PIES={pies_text}"
        )

    case_df = pd.DataFrame(case_rows)
    summary_df = pd.DataFrame(summary_rows)
    prefix = f"{args.data}_{args.model_variant}"
    case_csv = out_dir / f"{prefix}_case_metrics.csv"
    summary_csv = out_dir / f"{prefix}_summary.csv"
    case_df.to_csv(case_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    if len(case_df) >= 3:
        corr_cols = [c for c in ["pims_ij", "pibs_ij", "pies_ij", "dice_i", "dice_j"] if c in case_df.columns]
        case_df[corr_cols].corr().to_csv(out_dir / f"{prefix}_correlation_matrix.csv")
        (
            case_df.groupby(["prompt_i", "prompt_j"])[["pims_ij", "pibs_ij", "pies_ij"]]
            .mean()
            .reset_index()
            .to_csv(out_dir / f"{prefix}_antagonism.csv", index=False)
        )

    print("\n" + "=" * 72)
    print(f"RESULTS: {args.model_type} / {args.model_variant}")
    print("=" * 72)
    if len(summary_df) > 0:
        cols = ["mean_dice", "mean_nsd", "mean_pims", "mean_pibs", "mean_pies"]
        means = summary_df[cols].mean(numeric_only=True)
        N = len(summary_df)
        pies_cell = "N/A" if np.isnan(means.get("mean_pies", float("nan"))) else f"{means['mean_pies']:.4f}"
        print("PAPER TABLE ROW:")
        print(f"  {'Model':<32} | N   | Dice   | NSD    | PIMS   | PIBS   | PIES")
        print(
            f"  {args.model_variant:<32} | {N:<3d} | "
            f"{means['mean_dice']:.4f} | {means['mean_nsd']:.4f} | "
            f"{means['mean_pims']:.4f} | {means['mean_pibs']:.4f} | {pies_cell}"
        )
    else:
        print("No valid cases.")

    print(f"\nSaved:\n  {case_csv}\n  {summary_csv}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Paper-faithful cross-prompt stability evaluation: PRISM or MedSAM only",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model_type", required=True, choices=["prism", "medsam"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model_variant", default="model")
    p.add_argument("--data", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--prism_dir", required=True)
    p.add_argument("--prism_nn_dir", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--prompt_set", choices=["oracle", "noisy", "all", "mixed"], default="oracle")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--split", default="test")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_cases", type=int, default=-1)
    p.add_argument("--nsd_tolerance", type=float, default=5.0)
    p.add_argument("--save_qualitative", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
