"""Unified training script for the three paper reference baselines.

Modes:
  task_only       L_task = Dice + BCE only.
  naive_mse       L_task + lambda_mse * MSE(sigmoid(mask_i), sigmoid(mask_j)).
  full_stability  L_task + lambda_global * (lambda_s*PIMS + lambda_b*PIBS + lambda_e*PIES).

All trained models use PRISM as the promptable 3D backbone, matching the paper.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from metrics import naive_mse_consistency, soft_pibs, soft_pies, soft_pims
from utils import (
    add_repo_paths,
    build_prism_model,
    decode_with_prompt,
    dice_tensor,
    effective_lambda_for_epoch,
    get_prism_dataloader,
    get_prompt_types,
    sample_cross_prompts,
    set_seed,
    split_exists,
    task_loss_fn,
    unpack_batch,
)


def train_one_epoch(model, dataloader, optimizer, device, args, epoch):
    import torch

    model.train()
    eff_lambda_full = effective_lambda_for_epoch(
        epoch, args.warmup_epochs, args.ramp_epochs, args.lambda_global
    )
    eff_lambda_mse = effective_lambda_for_epoch(
        epoch, args.warmup_epochs, args.ramp_epochs, args.lambda_mse
    )

    prev_val_dice = getattr(args, "_prev_val_dice", float("nan"))
    stability_gate_open = (
        args.mode != "task_only"
        and (eff_lambda_full > 0 or eff_lambda_mse > 0)
        and (np.isnan(prev_val_dice) or prev_val_dice >= args.dice_floor)
    )

    totals = {
        "task": 0.0,
        "pims": 0.0,
        "pibs": 0.0,
        "pies": 0.0,
        "mse": 0.0,
        "stability": 0.0,
        "total": 0.0,
        "batches": 0,
    }

    for batch in dataloader:
        image, label, _, _ = unpack_batch(batch)
        image = image.to(device).float()
        label = label.to(device).float()
        if label.sum() <= 0:
            continue

        optimizer.zero_grad()
        image_embedding, feature_list = model.image_encoder(image)
        selected_prompts = sample_cross_prompts(args.active_prompt_types)

        masks, embeds, task_losses = [], [], []
        for ptype in selected_prompts:
            mask, dense_embeddings = decode_with_prompt(
                model=model,
                image_embedding=image_embedding,
                feature_list=feature_list,
                label=label,
                prompt_type=ptype,
                device=device,
            )
            if mask is None:
                continue
            masks.append(mask)
            embeds.append(dense_embeddings)
            task_losses.append(task_loss_fn(mask, label))

        if len(masks) < 2:
            continue

        loss_task = torch.stack(task_losses).mean()
        zero = torch.tensor(0.0, device=device)
        loss_pims = zero
        loss_pibs = zero
        loss_pies = zero
        loss_mse = zero
        stability_loss = zero
        effective_lambda = 0.0

        if args.mode == "naive_mse":
            loss_mse = naive_mse_consistency(masks[0], masks[1])
            stability_loss = loss_mse
            effective_lambda = eff_lambda_mse
        elif args.mode == "full_stability":
            loss_pims = soft_pims(masks[0], masks[1])
            loss_pibs = soft_pibs(masks[0], masks[1])
            loss_pies = soft_pies(embeds[0], embeds[1])
            stability_loss = (
                args.lambda_s * loss_pims
                + args.lambda_b * loss_pibs
                + args.lambda_e * loss_pies
            )
            effective_lambda = eff_lambda_full

        if args.mode != "task_only" and stability_gate_open:
            loss_total = loss_task + effective_lambda * stability_loss
        else:
            loss_total = loss_task

        loss_total.backward()
        if args.grad_clip is not None and args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        optimizer.step()

        totals["task"] += float(loss_task.detach().cpu())
        totals["pims"] += float(loss_pims.detach().cpu())
        totals["pibs"] += float(loss_pibs.detach().cpu())
        totals["pies"] += float(loss_pies.detach().cpu())
        totals["mse"] += float(loss_mse.detach().cpu())
        totals["stability"] += float(stability_loss.detach().cpu())
        totals["total"] += float(loss_total.detach().cpu())
        totals["batches"] += 1

        print(
            f"Epoch={epoch} | Mode={args.mode} | Prompts={tuple(selected_prompts)} | "
            f"Gate={'ON' if stability_gate_open else 'OFF'} | "
            f"Task={float(loss_task.detach().cpu()):.6f} | "
            f"PIMS={float(loss_pims.detach().cpu()):.6f} | "
            f"PIBS={float(loss_pibs.detach().cpu()):.6f} | "
            f"PIES={float(loss_pies.detach().cpu()):.6f} | "
            f"MSE={float(loss_mse.detach().cpu()):.6f} | "
            f"Stab={float(stability_loss.detach().cpu()):.6f} | "
            f"Total={float(loss_total.detach().cpu()):.6f}"
        )

    n = max(int(totals["batches"]), 1)
    return {
        "task": totals["task"] / n,
        "pims": totals["pims"] / n,
        "pibs": totals["pibs"] / n,
        "pies": totals["pies"] / n,
        "mse": totals["mse"] / n,
        "stability": totals["stability"] / n,
        "total": totals["total"] / n,
        "effective_lambda_full": eff_lambda_full,
        "effective_lambda_mse": eff_lambda_mse,
        "stability_gate_open": stability_gate_open,
    }


def validate(model, dataloader, device, args):
    import torch

    model.eval()
    all_dice, all_pims, all_pibs, all_pies = [], [], [], []
    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if args.n_val_batches > 0 and batch_idx >= args.n_val_batches:
                break
            image, label, _, _ = unpack_batch(batch)
            image = image.to(device).float()
            label = label.to(device).float()
            if label.sum() <= 0:
                continue

            image_embedding, feature_list = model.image_encoder(image)
            preds, embeds = {}, {}
            for ptype in args.active_prompt_types:
                mask, emb = decode_with_prompt(
                    model, image_embedding, feature_list, label, ptype, device
                )
                if mask is None:
                    continue
                preds[ptype] = mask
                embeds[ptype] = emb
                all_dice.append(dice_tensor(mask, label))

            keys = list(preds.keys())
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    pi, pj = keys[i], keys[j]
                    all_pims.append(float(soft_pims(preds[pi], preds[pj]).detach().cpu()))
                    all_pibs.append(float(soft_pibs(preds[pi], preds[pj]).detach().cpu()))
                    all_pies.append(float(soft_pies(embeds[pi], embeds[pj]).detach().cpu()))

    return {
        "val_dice": float(np.nanmean(all_dice)) if all_dice else float("nan"),
        "val_pims": float(np.nanmean(all_pims)) if all_pims else float("nan"),
        "val_pibs": float(np.nanmean(all_pibs)) if all_pibs else float("nan"),
        "val_pies": float(np.nanmean(all_pies)) if all_pies else float("nan"),
    }


def run_training(args):
    import torch

    set_seed(args.seed)
    add_repo_paths(args.prism_dir, args.prism_nn_dir)
    args.active_prompt_types = get_prompt_types(args.prompt_set)
    args._prev_val_dice = float("nan")

    save_path = Path(args.save_dir) / args.save_name
    save_path.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"Training mode : {args.mode}")
    print(f"Dataset       : {args.data}")
    print(f"Prompt set    : {args.prompt_set} -> {args.active_prompt_types}")
    print(f"Pretrained    : {args.pretrained_checkpoint}")
    print(f"LR/WD         : {args.lr} / {args.weight_decay}")
    print(f"Epochs        : {args.epochs}; warmup={args.warmup_epochs}; ramp={args.ramp_epochs}")
    print(f"Full weights  : lambda_global={args.lambda_global}, s={args.lambda_s}, b={args.lambda_b}, e={args.lambda_e}")
    print(f"Naive weight  : lambda_mse={args.lambda_mse}")
    print(f"Dice floor    : {args.dice_floor}")
    print(f"Output        : {save_path}")
    print("=" * 72)

    model = build_prism_model(
        device=args.device,
        image_size=args.image_size,
        prism_dir=args.prism_dir,
        pretrained_checkpoint=args.pretrained_checkpoint,
        split="train",
    )

    train_loader = get_prism_dataloader(
        args.data, args.data_dir, "train", args.image_size, args.num_workers, args.max_cases
    )

    val_loader = None
    if args.validate_every > 0:
        if split_exists(args.data_dir, args.val_split):
            val_loader = get_prism_dataloader(
                args.data,
                args.data_dir,
                args.val_split,
                args.image_size,
                args.num_workers,
                args.max_val_cases,
            )
        else:
            print(f"WARNING: split '{args.val_split}' not found in split.pkl; validation disabled.")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    log_path = save_path / "train_log.csv"
    log_fields = [
        "epoch", "mode", "dataset", "prompt_set", "prompt_types",
        "effective_lambda_full", "effective_lambda_mse", "stability_gate_open",
        "train_task_loss", "train_pims_loss", "train_pibs_loss", "train_pies_loss",
        "train_mse_loss", "train_stability_loss", "train_total_loss",
        "val_dice", "val_pims", "val_pibs", "val_pies",
        "lambda_global", "lambda_s", "lambda_b", "lambda_e", "lambda_mse",
        "lr", "time_sec",
    ]
    with open(log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=log_fields).writeheader()

    best_score = -float("inf")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        ep_log = train_one_epoch(model, train_loader, optimizer, args.device, args, epoch)
        scheduler.step()

        if val_loader is not None and epoch % args.validate_every == 0:
            val_log = validate(model, val_loader, args.device, args)
            if not np.isnan(val_log["val_dice"]):
                args._prev_val_dice = val_log["val_dice"]
        else:
            val_log = {"val_dice": float("nan"), "val_pims": float("nan"), "val_pibs": float("nan"), "val_pies": float("nan")}

        row = {
            "epoch": epoch,
            "mode": args.mode,
            "dataset": args.data,
            "prompt_set": args.prompt_set,
            "prompt_types": ",".join(args.active_prompt_types),
            "effective_lambda_full": round(ep_log["effective_lambda_full"], 8),
            "effective_lambda_mse": round(ep_log["effective_lambda_mse"], 8),
            "stability_gate_open": ep_log["stability_gate_open"],
            "train_task_loss": round(ep_log["task"], 6),
            "train_pims_loss": round(ep_log["pims"], 6),
            "train_pibs_loss": round(ep_log["pibs"], 6),
            "train_pies_loss": round(ep_log["pies"], 6),
            "train_mse_loss": round(ep_log["mse"], 6),
            "train_stability_loss": round(ep_log["stability"], 6),
            "train_total_loss": round(ep_log["total"], 6),
            "val_dice": round(val_log["val_dice"], 6) if not np.isnan(val_log["val_dice"]) else float("nan"),
            "val_pims": round(val_log["val_pims"], 6) if not np.isnan(val_log["val_pims"]) else float("nan"),
            "val_pibs": round(val_log["val_pibs"], 6) if not np.isnan(val_log["val_pibs"]) else float("nan"),
            "val_pies": round(val_log["val_pies"], 6) if not np.isnan(val_log["val_pies"]) else float("nan"),
            "lambda_global": args.lambda_global,
            "lambda_s": args.lambda_s,
            "lambda_b": args.lambda_b,
            "lambda_e": args.lambda_e,
            "lambda_mse": args.lambda_mse,
            "lr": args.lr,
            "time_sec": round(time.time() - t0, 2),
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=log_fields).writerow(row)

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            **row,
        }
        torch.save(ckpt, str(save_path / "latest.pth.tar"))
        score = val_log["val_dice"] if not np.isnan(val_log["val_dice"]) else -ep_log["task"]
        if score > best_score:
            best_score = score
            torch.save(ckpt, str(save_path / "best.pth.tar"))
            print(f"  -> Saved new best (score={score:.6f})")

        print(
            f"Epoch {epoch:3d}/{args.epochs} | Mode={args.mode} | "
            f"Task={ep_log['task']:.4f} | Stab={ep_log['stability']:.6f} | "
            f"ValDice={val_log['val_dice']:.4f} | Gate={'ON' if ep_log['stability_gate_open'] else 'OFF'} | "
            f"Time={row['time_sec']:.0f}s"
        )

    print("\nTraining complete.")
    print(f"  Log    : {log_path}")
    print(f"  Latest : {save_path / 'latest.pth.tar'}")
    print(f"  Best   : {save_path / 'best.pth.tar'}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Cross-prompt stability training for PRISM paper baselines",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", choices=["full_stability", "naive_mse", "task_only"], default="full_stability")
    p.add_argument("--data", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--save_dir", default="./checkpoints")
    p.add_argument("--save_name", required=True)
    p.add_argument("--prism_dir", required=True)
    p.add_argument("--prism_nn_dir", default=None)
    p.add_argument("--pretrained_checkpoint", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=75)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_cases", type=int, default=-1)
    p.add_argument("--max_val_cases", type=int, default=-1)
    p.add_argument("--lambda_global", type=float, default=0.001)
    p.add_argument("--lambda_s", type=float, default=0.5)
    p.add_argument("--lambda_b", type=float, default=0.3)
    p.add_argument("--lambda_e", type=float, default=0.1)
    p.add_argument("--lambda_mse", type=float, default=0.5)
    p.add_argument("--warmup_epochs", type=int, default=15)
    p.add_argument("--ramp_epochs", type=int, default=10)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--dice_floor", type=float, default=0.40)
    p.add_argument("--prompt_set", choices=["oracle", "noisy", "all", "mixed"], default="oracle")
    p.add_argument("--validate_every", type=int, default=1)
    p.add_argument("--n_val_batches", type=int, default=10)
    p.add_argument("--val_split", default="test")
    return p.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
