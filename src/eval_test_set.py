"""Final single-run evaluation on the held-out blind Test Set (712 images).

Strictly consumes a pre-selected checkpoint and pre-locked inference policy
(single-view or 4-view TTA) decided exclusively on the Validation Set.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch.utils.data import DataLoader

from .dataset import DEFAULT_SPLIT_PATH, RealWasteDataset, load_uint8_cache
from .evaluate_val import (
    build_error_and_sample_analysis,
    collect_split_predictions,
    compute_calibration_stats,
    load_model_from_checkpoint,
    plot_confidence_calibration,
    plot_validation_diagnostics,
)
from .gradcam import save_gradcam_audit_grid
from .models import CLASS_NAMES
from .models.config import ROOT
from .train import _get_git_commit, compute_classification_metrics

DEFAULT_TEST_OUTPUT_DIR = ROOT / "results/test_evaluation"


def evaluate_test_once(
    checkpoint_path: str | Path,
    *,
    use_tta: bool = False,
    data_dir: str | Path | None = None,
    split_path: Path = DEFAULT_SPLIT_PATH,
    cache_path: Path | None = None,
    results_dir: Path = DEFAULT_TEST_OUTPUT_DIR,
    figures_dir: Path = ROOT / "figures",
    figure_prefix: str = "test_",
    save_gradcam: bool = True,
    selection_reference: str | None = None,
) -> dict[str, Any]:
    """Run final evaluation once on the locked test split and export artifacts."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model_from_checkpoint(ckpt_file, device)
    img_sz = int(ckpt.get("image_size", 224))
    title = str(ckpt.get("title", ckpt.get("exp_id", ckpt_file.stem)))
    title_suffix = f"{title} + TTA" if use_tta else title

    preloaded = load_uint8_cache(cache_path) if (cache_path is not None and Path(cache_path).is_file()) else None
    test_ds = RealWasteDataset(
        "test",
        ckpt["model_name"],
        augment=False,
        image_size=(img_sz, img_sz),
        data_dir=data_dir,
        split_path=split_path,
        cache_path=cache_path,
        preloaded_cache=preloaded,
        allow_test=True,
    )
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    t0 = time.perf_counter()
    y_true, y_pred, confs_arr, test_nll = collect_split_predictions(
        model, test_loader, device, use_tta=use_tta
    )
    elapsed = time.perf_counter() - t0

    metrics = compute_classification_metrics(y_true, y_pred)
    metrics["nll_loss"] = test_nll
    calib_stats = compute_calibration_stats(y_true, y_pred, confs_arr)
    split_label = f"Test Set ({len(test_ds)} Sampel)"

    cm_fig, cls_fig = plot_validation_diagnostics(
        metrics,
        title_suffix,
        figures_dir,
        figure_prefix=figure_prefix,
        split_label=split_label,
        cm_filename=f"{figure_prefix}confusion_matrix.png",
        cls_filename=f"{figure_prefix}per_class_metrics.png",
    )
    cal_fig = plot_confidence_calibration(
        y_true,
        y_pred,
        confs_arr,
        calib_stats,
        title_suffix,
        figures_dir,
        figure_prefix=figure_prefix,
        split_label=split_label,
        cal_filename=f"{figure_prefix}confidence_calibration.png",
    )

    error_analysis, sample_rows = build_error_and_sample_analysis(
        test_ds, y_true, y_pred, confs_arr, metrics
    )

    gradcam_fig_str: str | None = None
    if save_gradcam:
        gradcam_path = save_gradcam_audit_grid(
            model,
            test_ds,
            sample_rows,
            device,
            figures_dir / f"{figure_prefix}gradcam_audit.png",
            title=f"Audit Grad-CAM {split_label} — {title_suffix}",
        )
        gradcam_fig_str = str(gradcam_path)

    def _public_sample(item: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in item.items() if k != "dataset_index"}

    correct_samples = [_public_sample(r) for r in sorted([r for r in sample_rows if r["correct"]], key=lambda x: -x["confidence"])[:5]]
    wrong_samples = [_public_sample(r) for r in sorted([r for r in sample_rows if not r["correct"]], key=lambda x: -x["confidence"])[:5]]

    per_class_csv = results_dir / "test_per_class_metrics.csv"
    with per_class_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for cls_name in CLASS_NAMES:
            writer.writerow({"class": cls_name, **metrics["per_class"][cls_name]})

    figures_payload = {
        "test_confusion_matrix": str(cm_fig),
        "test_per_class_metrics": str(cls_fig),
        "test_confidence_calibration": str(cal_fig),
    }
    if gradcam_fig_str is not None:
        figures_payload["test_gradcam_audit"] = gradcam_fig_str

    report = {
        "evaluation_split": "test_blind_once",
        "test_count": len(test_ds),
        "tta_enabled": bool(use_tta),
        "tta_views": 4 if use_tta else 1,
        "inference_seconds": round(elapsed, 3),
        "selection_reference": selection_reference,
        "reproducibility": {
            "torch_version": torch.__version__,
            "device": str(device),
            "cuda_device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "git_commit": _get_git_commit(),
        },
        "evaluated_model": {
            "exp_id": ckpt.get("exp_id"),
            "title": title,
            "model_name": ckpt.get("model_name"),
            "head_hidden_dim": ckpt.get("head_hidden_dim"),
            "unfreeze_last_n": ckpt.get("unfreeze_last_n"),
            "dropout": ckpt.get("dropout"),
            "image_size": img_sz,
            "best_epoch": ckpt.get("epoch"),
            "checkpoint": str(ckpt_file),
            "total_parameters": sum(p.numel() for p in model.parameters()),
        },
        "metrics": metrics,
        "error_analysis": error_analysis,
        "calibration": calib_stats,
        "representative_samples": {
            "correct_examples": correct_samples,
            "misclassified_examples": wrong_samples,
        },
        "figures": figures_payload,
        "per_class_csv": str(per_class_csv),
    }
    out_json = results_dir / "test_evaluation.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Blind Test Set evaluation saved: {out_json}")
    print(
        f"Test Metrics ({len(test_ds)} images, tta={use_tta}): "
        f"Acc={metrics['accuracy']*100:.2f}%, Macro F1={metrics['macro_f1']*100:.2f}%, "
        f"NLL={metrics['nll_loss']:.4f}, ECE={calib_stats['ece_10_bins']:.4f}, "
        f"Plastic->Metal={error_analysis['plastic_to_metal_count']}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--use-tta", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--split-path", type=Path, default=DEFAULT_SPLIT_PATH)
    parser.add_argument("--cache-path", type=Path, default=ROOT / "tmp/realwaste_224_uint8.npz")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_TEST_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--figure-prefix", type=str, default="test_")
    parser.add_argument("--no-gradcam", action="store_true")
    parser.add_argument("--selection-reference", type=str, default=None)
    args = parser.parse_args()

    evaluate_test_once(
        args.checkpoint,
        use_tta=args.use_tta,
        data_dir=args.data_dir,
        split_path=args.split_path,
        cache_path=args.cache_path,
        results_dir=args.results_dir,
        figures_dir=args.figures_dir,
        figure_prefix=args.figure_prefix,
        save_gradcam=not args.no_gradcam,
        selection_reference=args.selection_reference,
    )


if __name__ == "__main__":
    main()
