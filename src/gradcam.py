"""Grad-CAM explainability audit utilities for RealWaste CNN/MobileNetV3 models."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from .models import CLASS_NAMES, MobileNetV3Small
from .transforms import unnormalize_for_display


def compute_gradcam(
    model: torch.nn.Module,
    x: torch.Tensor,
    class_idx: int | None = None,
) -> tuple[np.ndarray, int]:
    """Compute normalized Grad-CAM heatmap [0, 1] for the final feature block.

    Supports frozen MobileNetV3-Small backbones by breaking the forward pass at
    the last convolutional feature map and taking autograd wrt those activations.
    """
    if x.ndim != 4 or x.size(0) != 1:
        raise ValueError(f"Expected single-sample tensor [1, C, H, W], got shape {tuple(x.shape)}")

    was_training = model.training
    model.eval()
    try:
        if isinstance(model, MobileNetV3Small):
            net = model.network
            with torch.no_grad():
                feats = net.features(x)
            feats = feats.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = net.classifier(torch.flatten(net.avgpool(feats), 1))
                pred_idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                (grad,) = torch.autograd.grad(logits[0, pred_idx], feats)
        else:
            # Generic fallback for CNNBaseline (expects .features and .classifier)
            with torch.no_grad():
                feats = model.features(x)
            feats = feats.detach().requires_grad_(True)
            with torch.enable_grad():
                logits = model.classifier(feats)
                pred_idx = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)
                (grad,) = torch.autograd.grad(logits[0, pred_idx], feats)

        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feats).sum(dim=1))[0].detach().cpu().numpy()
        cam = cam - float(cam.min())
        max_val = float(cam.max())
        if max_val > 1e-8:
            cam = cam / max_val
        return cam.astype(np.float32), pred_idx
    finally:
        model.train(was_training)


def overlay_gradcam(rgb_float: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend an RGB [0, 1] image with a resized Grad-CAM heatmap."""
    h, w = rgb_float.shape[:2]
    cam_pil = Image.fromarray(np.uint8(np.clip(cam, 0.0, 1.0) * 255))
    cam_resized = np.asarray(cam_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(cam_resized)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * np.clip(rgb_float, 0.0, 1.0) + alpha * heat_rgb
    return np.clip(blended, 0.0, 1.0)


def save_gradcam_audit_grid(
    model: torch.nn.Module,
    dataset: Any,
    sample_records: list[dict[str, Any]],
    device: torch.device,
    output_path: str | Path,
    *,
    title: str = "Audit Grad-CAM Validation Set",
    n_per_row: int = 4,
) -> Path:
    """Save 2xN Grad-CAM grid: Row 1 = confident correct, Row 2 = confident wrong."""
    correct = sorted([r for r in sample_records if r["correct"]], key=lambda x: -x["confidence"])[:n_per_row]
    wrong = sorted([r for r in sample_records if not r["correct"]], key=lambda x: -x["confidence"])[:n_per_row]

    cols = max(1, min(n_per_row, max(len(correct), len(wrong))))
    fig, axes = plt.subplots(2, cols * 2, figsize=(3.2 * cols, 5.4), dpi=220)
    if cols == 1:
        axes = np.asarray(axes).reshape(2, 2)

    def _draw_row(row_idx: int, items: list[dict[str, Any]], status_color: str) -> None:
        for slot in range(cols):
            ax_img = axes[row_idx, slot * 2]
            ax_cam = axes[row_idx, slot * 2 + 1]
            if slot >= len(items):
                ax_img.axis("off")
                ax_cam.axis("off")
                continue
            item = items[slot]
            ds_idx = int(item["dataset_index"])
            tensor, _ = dataset[ds_idx]
            x = tensor.unsqueeze(0).to(device)
            pred_cls_idx = CLASS_NAMES.index(item["pred_label"])
            cam, _ = compute_gradcam(model, x, class_idx=pred_cls_idx)
            rgb = unnormalize_for_display(tensor, dataset.model_name)
            ov = overlay_gradcam(rgb, cam, alpha=0.45)

            gt_short = item["true_label"].replace("Miscellaneous Trash", "Misc.").replace("Food Organics", "Food Org.")
            pr_short = item["pred_label"].replace("Miscellaneous Trash", "Misc.").replace("Food Organics", "Food Org.")
            ax_img.imshow(rgb)
            ax_img.set_title(f"GT: {gt_short}", fontsize=8, fontweight="bold")
            ax_img.axis("off")

            ax_cam.imshow(ov)
            ax_cam.set_title(f"Pred: {pr_short}\n({item['confidence']*100:.1f}%)", fontsize=8, color=status_color, fontweight="bold")
            ax_cam.axis("off")

    _draw_row(0, correct, "#059669")
    _draw_row(1, wrong, "#DC2626")

    fig.suptitle(f"{title} (Atas: Prediksi Benar | Bawah: Overconfident Error)", fontweight="bold", fontsize=10.5, y=0.98)
    fig.subplots_adjust(top=0.84, bottom=0.04, left=0.02, right=0.98, hspace=0.35, wspace=0.08)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
