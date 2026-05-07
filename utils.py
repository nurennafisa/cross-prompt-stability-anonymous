"""Shared utilities for cross-prompt stability training and evaluation."""

from __future__ import annotations

import pickle
import random
import sys
from pathlib import Path

import numpy as np

ORACLE_PROMPTS = ["point", "box", "scribble"]
NOISY_PROMPTS = ["point_jitter15", "box_dil15", "scribble_sparse60"]
ALL_PROMPTS = ORACLE_PROMPTS + NOISY_PROMPTS


def add_repo_paths(prism_dir=None, prism_nn_dir=None):
    """Add local PRISM/prism_nn paths without hard-coding a workstation path."""
    for path in [prism_nn_dir, prism_dir]:
        if path:
            p = str(Path(path).resolve())
            if p not in sys.path:
                sys.path.insert(0, p)


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_prompt_types(prompt_set):
    if prompt_set == "oracle":
        return ORACLE_PROMPTS
    if prompt_set == "noisy":
        return NOISY_PROMPTS
    if prompt_set in ("all", "mixed"):
        return ALL_PROMPTS
    raise ValueError(f"Unknown prompt_set: {prompt_set}")


def unpack_batch(batch):
    if len(batch) == 3:
        image, label, image_path = batch
        subject_save = None
    elif len(batch) == 4:
        image, label, image_path, subject_save = batch
    else:
        raise ValueError(f"Unexpected batch length: {len(batch)}")
    return image, label, image_path, subject_save


def normalize_batch_shape(image, label):
    while image.dim() > 5:
        image = image.squeeze(0)
    while label.dim() > 5:
        label = label.squeeze(0)
    if image.dim() == 4:
        image = image.unsqueeze(0)
    if label.dim() == 4:
        label = label.unsqueeze(0)
    return image, label


def safe_mean(values):
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if arr.size else float("nan")


def case_id_from_path(image_path, idx):
    try:
        p = Path(image_path[0])
        return p.parent.name if p.parent.name else p.stem
    except Exception:
        return f"case_{idx:04d}"


def split_exists(data_dir, split_name):
    split_path = Path(data_dir) / "split.pkl"
    if not split_path.exists():
        return False
    try:
        with open(split_path, "rb") as f:
            obj = pickle.load(f)
        split = obj if isinstance(obj, dict) else obj[0]
        return split_name in split
    except Exception:
        return False


def get_prism_dataloader(data, data_dir, split, image_size, num_workers, max_cases=-1):
    from torch.utils.data import DataLoader, Subset
    from src.dataset.dataloader import Dataset_promise

    class ArgsObj:
        pass

    args_data = ArgsObj()
    args_data.image_size = image_size
    args_data.split = split

    dataset = Dataset_promise(
        data=data,
        data_dir=data_dir,
        split=split,
        image_size=image_size,
        args=args_data,
    )
    print(f"Original {split} dataset size: {len(dataset)}")

    if max_cases is not None and max_cases > 0:
        n = min(max_cases, len(dataset))
        dataset = Subset(dataset, list(range(n)))
        print(f"Using only {n} {split} cases")

    return DataLoader(dataset, batch_size=1, shuffle=(split == "train"), num_workers=num_workers)


def build_prism_model(device, image_size, prism_dir, pretrained_checkpoint=None, split="train"):
    """Build PRISM SAM3D and optionally load pretrained SAM-Med3D Turbo weights."""
    add_repo_paths(prism_dir=prism_dir)

    from src.config.config_args import parser
    from src.models.build_sam3D import build_sam3D_vit_b_ori

    args_model = parser.parse_args([])
    args_model.image_size = int(image_size)
    args_model.device = device
    args_model.split = split
    args_model.multiple_outputs = False
    args_model.num_multiple_outputs = 3
    args_model.refine = (split != "train")
    args_model.refine_test = (split != "train")
    args_model.use_sam3d_turbo = pretrained_checkpoint is not None

    if pretrained_checkpoint is not None:
        print(f"Loading pretrained SAM3D weights from: {pretrained_checkpoint}")
    else:
        print("WARNING: pretrained_checkpoint=None; PRISM starts from random init.")

    return build_sam3D_vit_b_ori(args=args_model, checkpoint=pretrained_checkpoint).to(device)


def load_prism_checkpoint(model, checkpoint_path, device):
    import torch

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


def build_prompt(ptype, label, device):
    """Build point/box/scribble prompt in the PRISM format used in the original scripts."""
    import torch

    pos = torch.argwhere(label > 0)
    if len(pos) == 0:
        return None, None

    _, _, z, y, x = pos[random.randint(0, len(pos) - 1)]
    D, H, W = label.shape[-3], label.shape[-2], label.shape[-1]

    if ptype in ["point", "point_jitter15"]:
        if ptype == "point_jitter15":
            jitter = torch.randint(-15, 16, (3,), device=label.device)
            x = torch.clamp(x + jitter[0], 0, W - 1)
            y = torch.clamp(y + jitter[1], 0, H - 1)
            z = torch.clamp(z + jitter[2], 0, D - 1)
        point_coords = torch.stack([x.float(), y.float(), z.float()]).view(1, 1, 3).to(device)
        point_labels = torch.ones((1, 1), device=device, dtype=torch.float32)
        return (point_coords, point_labels), None

    if ptype in ["box", "box_dil15"]:
        coords = pos[:, 2:]  # z,y,x
        zmin, ymin, xmin = coords.min(dim=0).values
        zmax, ymax, xmax = coords.max(dim=0).values
        if ptype == "box_dil15":
            margin = 15
            xmin = torch.clamp(xmin - margin, 0, W - 1)
            ymin = torch.clamp(ymin - margin, 0, H - 1)
            zmin = torch.clamp(zmin - margin, 0, D - 1)
            xmax = torch.clamp(xmax + margin, 0, W - 1)
            ymax = torch.clamp(ymax + margin, 0, H - 1)
            zmax = torch.clamp(zmax + margin, 0, D - 1)
        box = torch.stack([
            xmin.float(), ymin.float(), zmin.float(),
            xmax.float(), ymax.float(), zmax.float(),
        ]).view(1, 1, 6).to(device)
        return None, box

    if ptype in ["scribble", "scribble_sparse60"]:
        base_k = min(50, len(pos))
        k = max(1, int(base_k * 0.60)) if ptype == "scribble_sparse60" else base_k
        idx = torch.randperm(len(pos), device=pos.device)[:k]
        pts = pos[idx][:, 2:]       # z,y,x
        pts = pts[:, [2, 1, 0]]     # x,y,z
        pts = pts.unsqueeze(0).to(device).float()
        point_labels = torch.ones((1, pts.shape[1]), device=device, dtype=torch.float32)
        return (pts, point_labels), None

    raise ValueError(f"Unknown prompt type: {ptype}")


def decode_with_prompt(model, image_embedding, feature_list, label, prompt_type, device):
    """Decode one PRISM prompt; returns (mask_logits, dense_embeddings)."""
    import torch
    import torch.nn.functional as F

    prev_masks = torch.zeros_like(label, dtype=torch.float32).to(device)
    prev_masks = F.interpolate(prev_masks, scale_factor=0.25, mode="trilinear", align_corners=False)

    points, boxes = build_prompt(prompt_type, label, device)
    if points is None and boxes is None:
        return None, None

    sparse_embeddings, dense_embeddings = model.prompt_encoder(
        points=points,
        boxes=boxes,
        masks=prev_masks,
        image_embeddings=image_embedding,
    )

    mask, pred_dice = model.mask_decoder(
        prompt_embeddings=sparse_embeddings,
        image_embeddings=dense_embeddings,
        feature_list=feature_list,
    )

    use_multi = getattr(model.mask_decoder.args, "multiple_outputs", False)
    if use_multi:
        _, idx = torch.max(pred_dice, dim=1)
        mask = mask[torch.arange(mask.size(0), device=mask.device), idx]

    if mask.dim() == 4:
        mask = mask.unsqueeze(1)

    mask = F.interpolate(mask, size=label.shape[-3:], mode="trilinear", align_corners=False)
    return mask, dense_embeddings


def sample_cross_prompts(prompt_types):
    if len(prompt_types) < 2:
        raise ValueError("Cross-prompt training requires at least two prompt types.")
    return random.sample(prompt_types, 2)


def task_loss_fn(pred_logits, label):
    import torch
    import torch.nn.functional as F

    label = label.float()
    ce = F.binary_cross_entropy_with_logits(pred_logits, label)
    sig = torch.sigmoid(pred_logits)
    smooth = 1e-5
    inter = (sig * label).sum(dim=(-3, -2, -1))
    denom = (sig + label).sum(dim=(-3, -2, -1))
    dice = 1.0 - (2.0 * inter + smooth) / (denom + smooth)
    return 0.5 * ce + 0.5 * dice.mean()


def dice_tensor(pred_logits, label, threshold=0.5):
    import torch

    pred = torch.sigmoid(pred_logits) > threshold
    gt = label > 0
    denom = pred.sum() + gt.sum()
    if denom == 0:
        return float("nan")
    return float((2.0 * torch.logical_and(pred, gt).sum() / denom).detach().cpu())


def effective_lambda_for_epoch(epoch, warmup_epochs, ramp_epochs, final_lambda):
    if epoch <= warmup_epochs:
        return 0.0
    ramp = min(1.0, (epoch - warmup_epochs) / max(float(ramp_epochs), 1.0))
    return float(final_lambda) * ramp


def save_overlay(image_np, label_np, pred_np, out_path, title=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        z = int(np.argmax(label_np.sum(axis=(1, 2)))) if label_np.sum() > 0 else label_np.shape[0] // 2
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image_np[z], cmap="gray"); axes[0].set_title("Image patch"); axes[0].axis("off")
        axes[1].imshow(label_np[z], cmap="hot"); axes[1].set_title("GT"); axes[1].axis("off")
        axes[2].imshow(image_np[z], cmap="gray")
        axes[2].imshow(pred_np[z] > 0.5, cmap="jet", alpha=0.5)
        axes[2].set_title("Prediction"); axes[2].axis("off")
        plt.suptitle(title, fontsize=9)
        plt.tight_layout()
        plt.savefig(str(out_path), dpi=120, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"Overlay failed: {e}")
