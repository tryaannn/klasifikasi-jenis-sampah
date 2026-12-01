"""Offline synthetic smoke tests for Progress 4 dataset, 2-stage training, and validation evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.dataset import RealWasteDataset, build_uint8_cache, resolve_realwaste_root
from src.eval_test_set import evaluate_test_once
from src.evaluate_val import benchmark_candidates_tta, evaluate_validation
from src.gradcam import compute_gradcam
from src.models import CLASS_NAMES, MobileNetV3Small
from src.train import run_all_experiments


def _create_synthetic_realwaste(root: Path, per_class: int = 6) -> tuple[Path, Path, Path]:
    data_root = root / "raw_data" / "RealWaste"
    split_dict = {"train": [], "validation": [], "test": []}
    rng = np.random.default_rng(42)

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            fname = f"{cls_name}_{i}.jpg"
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = (arr[:, :, 0] // 2) + cls_idx * 12
            Image.fromarray(arr).save(cls_dir / fname)
            rel = f"{cls_name}/{fname}"
            if i < per_class - 2:
                split_dict["train"].append(rel)
            elif i == per_class - 2:
                split_dict["validation"].append(rel)
            else:
                split_dict["test"].append(rel)

    split_path = root / "split.json"
    split_path.write_text(json.dumps(split_dict), encoding="utf-8")

    weights_payload = {
        "metadata": {"source_split": "train_only"},
        "inverse_class_frequency_weights": {
            "normalized_mean_1": {c: 1.0 for c in CLASS_NAMES}
        },
    }
    weights_path = root / "class_weights.json"
    weights_path.write_text(json.dumps(weights_payload), encoding="utf-8")
    return root / "raw_data", split_path, weights_path


def test_anti_leakage_guards_and_cache(tmp_path: Path) -> None:
    raw_dir, split_path, _ = _create_synthetic_realwaste(tmp_path, per_class=4)
    resolved = resolve_realwaste_root(raw_dir)
    assert resolved.name == "RealWaste"

    cache_path = build_uint8_cache(raw_dir, tmp_path / "cache224.npz", split_path, image_size=(224, 224))
    assert cache_path.is_file()

    # Test split MUST be blocked by default during Progress 4
    with pytest.raises(PermissionError):
        RealWasteDataset("test", "cnn_baseline", split_path=split_path, cache_path=cache_path)

    # Augmentation MUST be blocked on validation split
    with pytest.raises(ValueError):
        RealWasteDataset(
            "validation", "mobilenet_v3_small", augment=True, image_size=(224, 224),
            split_path=split_path, cache_path=cache_path
        )


def test_end_to_end_ablation_224_and_2stage_smoke(tmp_path: Path) -> None:
    raw_dir, split_path, weights_path = _create_synthetic_realwaste(tmp_path, per_class=5)
    cache_path = tmp_path / "realwaste_224_uint8.npz"
    out_dir = tmp_path / "results_p4"
    fig_dir = tmp_path / "figures_p4"

    summaries = run_all_experiments(
        ["ablation224"],
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        weights_path=weights_path,
        output_dir=out_dir,
        figures_dir=fig_dir,
        epochs_override=3,
        stage1_override=1,
        pretrained_override=False,
        patience=5,
        seed=42,
    )

    assert len(summaries) == 4
    assert all(not s["dataset_counts"]["test_used"] for s in summaries)
    assert all(s["spec"]["image_size"] == 224 for s in summaries)
    assert (fig_dir / "p4_sanity_train_val_batch.png").is_file()
    assert (out_dir / "experiment_comparison.json").is_file()
    assert (out_dir / "experiment_comparison.csv").is_file()

    # Verify 2-stage experiments saved Stage 1 checkpoint and transitioned to Stage 2
    for s in summaries:
        exp_dir = out_dir / s["spec"]["exp_id"]
        assert (exp_dir / "best_model.pt").is_file()
        assert (exp_dir / "history.csv").is_file()
        assert (exp_dir / "summary.json").is_file()
        if s["spec"]["stage1_epochs"] > 0:
            assert (exp_dir / "stage1_best.pt").is_file()
            hist = json.loads((exp_dir / "history.json").read_text(encoding="utf-8"))
            assert [h["stage"] for h in hist] == [1, 2, 2]

    report = evaluate_validation(
        results_dir=out_dir,
        figures_dir=fig_dir,
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
    )
    assert report["evaluation_split"] == "validation_only"
    assert report["test_set_untouched"] is True
    assert report["validation_count"] == 9
    assert len(report["error_analysis"]["weakest_3_classes"]) == 3
    assert "ece_10_bins" in report["calibration"]
    assert "git_commit" in report["reproducibility"]
    for fig_path in report["figures"].values():
        assert Path(fig_path).is_file()
    assert (out_dir / "val_best_model_evaluation.json").is_file()


def test_gradcam_and_ablation_p5_smoke(tmp_path: Path) -> None:
    raw_dir, split_path, weights_path = _create_synthetic_realwaste(tmp_path, per_class=5)
    cache_path = tmp_path / "realwaste_224_uint8.npz"
    out_dir = tmp_path / "results_p5"
    fig_dir = tmp_path / "figures_p5"

    # Unit check Grad-CAM on partially frozen MobileNetV3-Small
    m = MobileNetV3Small(num_classes=9, pretrained=False, freeze_backbone=True)
    m.set_trainable_feature_blocks(2)
    cam, cls_idx = compute_gradcam(m, torch.rand(1, 3, 224, 224))
    assert cam.ndim == 2 and cam.shape == (7, 7)
    assert np.isfinite(cam).all() and cam.min() >= 0.0 and cam.max() <= 1.0
    assert 0 <= cls_idx < 9

    summaries = run_all_experiments(
        ["ablation_p5"],
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        weights_path=weights_path,
        output_dir=out_dir,
        figures_dir=fig_dir,
        epochs_override=3,
        stage1_override=1,
        pretrained_override=False,
        patience=5,
        seed=42,
    )
    assert len(summaries) == 4
    assert all(not s["dataset_counts"]["test_used"] for s in summaries)
    assert all("clean_train_accuracy" in s and "clean_train_val_gap" in s for s in summaries)
    assert (fig_dir / "p5_sanity_train_val_batch.png").is_file()

    report = evaluate_validation(
        results_dir=out_dir,
        figures_dir=fig_dir,
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        figure_prefix="p5_",
        save_gradcam=True,
    )
    assert report["test_set_untouched"] is True
    assert "val_gradcam_audit" in report["figures"]
    assert Path(report["figures"]["val_gradcam_audit"]).is_file()


def test_exp16_tta_and_test_evaluation_smoke(tmp_path: Path) -> None:
    raw_dir, split_path, weights_path = _create_synthetic_realwaste(tmp_path, per_class=5)
    cache_path = tmp_path / "realwaste_224_uint8.npz"
    out_dir = tmp_path / "results_p6"
    fig_dir = tmp_path / "figures_p6"
    test_out = tmp_path / "results_test"

    summaries = run_all_experiments(
        ["ablation_p6"],
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        weights_path=weights_path,
        output_dir=out_dir,
        figures_dir=fig_dir,
        epochs_override=3,
        stage1_override=1,
        pretrained_override=False,
        patience=5,
        seed=42,
    )
    assert len(summaries) == 1
    s = summaries[0]
    assert s["spec"]["exp_id"] == "exp16_mobilenet_224_compact_head"
    assert s["spec"]["head_hidden_dim"] == 128
    assert s["model_stats"]["trainable_parameters"] == 425561
    assert not s["dataset_counts"]["test_used"]

    ckpt_path = out_dir / "exp16_mobilenet_224_compact_head" / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert ckpt["head_hidden_dim"] == 128

    val_report = evaluate_validation(
        results_dir=out_dir,
        figures_dir=fig_dir,
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        figure_prefix="p6_",
        target_exp="exp16_mobilenet_224_compact_head",
        use_tta=True,
        save_gradcam=True,
    )
    assert val_report["test_set_untouched"] is True
    assert val_report["tta_enabled"] is True

    tta_cmp = benchmark_candidates_tta(
        results_dir=out_dir,
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
    )
    assert tta_cmp["test_set_untouched"] is True
    assert len(tta_cmp["candidates"]) == 2
    assert {c["use_tta"] for c in tta_cmp["candidates"]} == {False, True}

    test_report = evaluate_test_once(
        ckpt_path,
        use_tta=True,
        data_dir=raw_dir,
        split_path=split_path,
        cache_path=cache_path,
        results_dir=test_out,
        figures_dir=fig_dir,
        figure_prefix="test_",
        save_gradcam=True,
        selection_reference="synthetic_smoke",
    )
    assert test_report["evaluation_split"] == "test_blind_once"
    assert test_report["test_count"] == 9
    assert test_report["tta_enabled"] is True
    assert (test_out / "test_evaluation.json").is_file()
    assert (test_out / "test_per_class_metrics.csv").is_file()
    for fig_path in test_report["figures"].values():
        assert Path(fig_path).is_file()
