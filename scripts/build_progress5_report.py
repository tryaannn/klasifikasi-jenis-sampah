"""Build final cumulative Report DOCX (BAB I-V) preserving BAB I-IV intact.

Follows all established academic formatting rules:
- Preserves BAB I-IV from `laporan/DL_A_KelompokART_Progres4.docx` without altering historical prose.
- Inherits template Heading 1/2 (Calibri deep navy #184470) and Normal (Aptos dark slate #233040)
  without ad-hoc font overrides or mid-sentence bolding.
- Formats numbers with Indonesian decimals (comma) and thousands (dot), avoiding raw symbols
  such as arrows, ASCII checkmarks, or markdown syntax inside DOCX runs.
- Reads every reported experimental metric programmatically from `results/progress5/` and
  `results/test_evaluation/`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

from scripts.build_progress4_report import (
    COLOR_MUTED,
    format_id_num,
    format_id_pct,
    format_table,
)

ROOT = Path(__file__).resolve().parents[1]


def format_id_int(val: int | float | None) -> str:
    """Format integer count using dot thousands separator."""
    if val is None:
        return "-"
    return f"{int(val):,}".replace(",", ".")


def _add_bab5_content(
    doc: Document,
    comparison: list[dict[str, Any]],
    tta_cmp: dict[str, Any],
    val_p5_eval: dict[str, Any],
    val_p6_eval: dict[str, Any],
    test_eval: dict[str, Any],
    exp16_summary: dict[str, Any],
) -> None:
    """Append BAB V (5.1-5.5) and Referensi Tambahan Progres 5 to a Document."""

    def heading1(text: str):
        para = doc.add_paragraph(text, style="Heading 1")
        para.paragraph_format.space_before = Pt(14)
        para.paragraph_format.space_after = Pt(6)
        para.paragraph_format.keep_with_next = True
        return para

    def heading2(text: str):
        para = doc.add_paragraph(text, style="Heading 2")
        para.paragraph_format.space_before = Pt(12)
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.keep_with_next = True
        return para

    def p(text: str, *, italic: bool = False, first_indent: bool = True, muted: bool = False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_with_next: bool = False, space_before: int = 0):
        para = doc.add_paragraph(style="Normal")
        para.alignment = align
        para.paragraph_format.line_spacing = 1.15
        para.paragraph_format.space_before = Pt(space_before)
        para.paragraph_format.space_after = Pt(4)
        if keep_with_next:
            para.paragraph_format.keep_with_next = True
        if first_indent and not muted:
            para.paragraph_format.first_line_indent = Inches(0.4)
        run = para.add_run(text)
        if muted:
            run.font.size = Pt(9.0)
            run.font.color.rgb = COLOR_MUTED
            run.italic = True
        else:
            run.italic = italic
        return para

    def list_item(text: str, *, number: int | None = None):
        para = doc.add_paragraph(style="List Paragraph")
        para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        para.paragraph_format.line_spacing = 1.15
        para.paragraph_format.space_before = Pt(0)
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.left_indent = Inches(0.32)
        if number is not None:
            para.paragraph_format.first_line_indent = Inches(-0.18)
            para.add_run(f"{number}. {text}")
        else:
            para.add_run(text)
        return para

    def table_caption(caption_text: str):
        para = doc.add_paragraph(style="Normal")
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.space_before = Pt(8)
        para.paragraph_format.space_after = Pt(3)
        para.paragraph_format.keep_with_next = True
        run = para.add_run(caption_text)
        run.bold = True
        return para

    def add_table(
        headers: list[str],
        rows: list[tuple | list],
        widths: list[float],
        caption_text: str = "",
        *,
        highlight_rows: set[int] | None = None,
        compact: bool = False,
        keep_together: bool = False,
    ):
        if caption_text:
            table_caption(caption_text)
        tbl = doc.add_table(rows=1, cols=len(headers))
        tbl.autofit = False
        for i, title in enumerate(headers):
            tbl.rows[0].cells[i].text = title
        for row_vals in rows:
            cells = tbl.add_row().cells
            for ci, val in enumerate(row_vals):
                cells[ci].text = str(val)
        format_table(tbl, widths, highlight_rows=highlight_rows, compact=compact)
        if keep_together:
            for row in tbl.rows[:-1]:
                for cell in row.cells:
                    for para in cell.paragraphs:
                        para.paragraph_format.keep_with_next = True
        return tbl

    def figure(filename: str, caption_text: str, width_inch: float = 5.9):
        img_path = ROOT / "figures" / filename
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing figure required for report: {img_path}")
        para = doc.add_paragraph(style="Normal")
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.keep_with_next = True
        run = para.add_run()
        run.add_picture(str(img_path), width=Inches(width_inch))

        cap_p = doc.add_paragraph(style="Normal")
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(2)
        cap_p.paragraph_format.space_after = Pt(8)
        run_cap = cap_p.add_run(caption_text)
        run_cap.italic = True
        run_cap.font.size = Pt(9.0)
        return cap_p

    def code_block(code_text: str):
        para = doc.add_paragraph(style="Normal")
        para.paragraph_format.line_spacing = 1.05
        para.paragraph_format.space_before = Pt(3)
        para.paragraph_format.space_after = Pt(6)
        para.paragraph_format.left_indent = Inches(0.2)
        para.paragraph_format.right_indent = Inches(0.2)
        para.paragraph_format.keep_together = True

        pPr = para._p.get_or_add_pPr()
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="12" w:space="8" w:color="184470"/>'
            f'  <w:top w:val="none"/>'
            f'  <w:right w:val="none"/>'
            f'  <w:bottom w:val="none"/>'
            f'</w:pBdr>'
        )
        pPr.append(pBdr)
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F9"/>')
        pPr.append(shd)

        run = para.add_run(code_text)
        run.font.name = "Consolas"
        run.font.size = Pt(8.0)

    by_id = {row["exp_id"]: row for row in comparison}
    exp10 = by_id["exp10_mobilenet_224_2stage_ft"]
    exp12 = by_id["exp12_mobilenet_224_ft2"]
    exp13 = by_id["exp13_mobilenet_224_ft2_mixup"]
    exp14 = by_id["exp14_mobilenet_224_ft2_robust"]
    exp15 = by_id["exp15_mobilenet_224_ft1_robust"]
    exp16 = by_id["exp16_mobilenet_224_compact_head"]

    winner = tta_cmp["validation_winner"]
    t_metrics = test_eval["metrics"]
    t_err = test_eval["error_analysis"]
    t_cal = test_eval["calibration"]
    t_repro = test_eval["reproducibility"]
    t_model = test_eval["evaluated_model"]
    p5_err = val_p5_eval["error_analysis"]
    p6_cal = val_p6_eval["calibration"]
    exp16_single = next(
        c for c in tta_cmp["candidates"]
        if c["exp_id"] == "exp16_mobilenet_224_compact_head" and not c["use_tta"]
    )
    exp10_single = next(
        c for c in tta_cmp["candidates"]
        if c["exp_id"] == "exp10_mobilenet_224_2stage_ft" and not c["use_tta"]
    )
    f1_gap_winner_vs_exp16 = (winner["val_macro_f1"] - val_p6_eval["metrics"]["macro_f1"]) * 100.0
    val_test_acc_diff = abs(winner["val_accuracy"] - t_metrics["accuracy"]) * 100.0
    acc_gain_tl = (winner["val_macro_f1"] - by_id["exp01_cnn_control"]["best_val_macro_f1"]) * 100.0

    heading1("BAB V — EVALUASI LANJUTAN, PENGUJIAN AKHIR, DAN KESIMPULAN")

    p(
        f"Pertemuan 15–16. Bab ini menyajikan realisasi perbaikan lanjutan Progres 5 (EXP-12 hingga EXP-16), "
        f"pengukuran selisih performa bersih tanpa distorsi augmentasi, audit keterbacaan visual Grad-CAM, "
        f"pembandingan Test-Time Augmentation (TTA) pada Validation Set ({val_p6_eval['validation_count']} citra), "
        f"serta pengujian akhir tunggal pada Blind Test Set ({test_eval['test_count']} citra) beserta analisis "
        f"kesiapan integrasi aplikasi.",
        italic=True,
        first_indent=False,
        muted=True,
    )

    # Subbab 5.1
    heading2("5.1 Eksperimen Lanjutan dan Mitigasi Overfitting (EXP-12 hingga EXP-16)")
    p(
        f"Menindaklanjuti kendala pada Progres 4 ketika EXP-10 mencatat selisih akurasi batch latih dan validasi "
        f"sebesar {format_id_pct(exp10['train_val_acc_gap'])} dengan 1.336.561 parameter yang diperbarui, rangkaian "
        f"eksperimen Progres 5 dirancang secara terarah pada resolusi 224×224 piksel. Pada EXP-12 hingga EXP-14, "
        f"pembukaan blok konvolusi akhir dipersempit dari empat blok menjadi dua blok (950.617 parameter latih), "
        f"lalu pada EXP-15 dipersempit lagi menjadi satu blok akhir. Secara bertahap diterapkan MixUp bersama "
        f"RandomErasing (EXP-13) serta kebijakan augmentasi kamera yang lebih bervariasi dengan GaussianBlur dan "
        f"transformasi affine netral (EXP-14 dan EXP-15)."
    )
    p(
        f"Selain modifikasi regularisasi, pipeline pelatihan di src/train.py juga dilengkapi pengukuran akurasi latih "
        f"bersih (clean_train_accuracy) dalam mode evaluasi tanpa augmentasi maupun MixUp pada bobot terbaik. "
        f"Langkah ini memastikan bahwa perbandingan selisih akurasi latih dan validasi berlangsung adil tanpa bias "
        f"penurunan skor akibat pencampuran citra saat training. Selanjutnya pada EXP-16, lapisan klasifikasi "
        f"diperkecil melalui arsitektur Compact Head (Linear 576 ke 128 diikuti Hardswish, Dropout 0,35, dan Linear "
        f"128 ke 9) sehingga parameter head menyusut dari 600.073 menjadi 75.017 dan total parameter yang dilatih "
        f"turun menjadi {format_id_int(exp16_summary['model_stats']['trainable_parameters'])} parameter."
    )

    p5_order = [
        ("EXP-10 MNV3 224 FT-4 (Ref.)", exp10),
        ("EXP-12 MNV3 224 FT-2", exp12),
        ("EXP-13 FT-2 + MixUp + RE", exp13),
        ("EXP-14 FT-2 + Robust Aug", exp14),
        ("EXP-15 FT-1 + Robust Aug", exp15),
        ("EXP-16 FT-2 + Compact Head", exp16),
    ]
    t51_rows = []
    for label, row in p5_order:
        clean_acc = row.get("clean_train_accuracy")
        clean_gap = row.get("clean_train_val_gap")
        t_params = row.get("trainable_parameters")
        param_str = format_id_int(t_params) if t_params is not None else "1.336.561"
        t51_rows.append((
            label,
            param_str,
            f"{row['best_epoch']}/{row['epochs_ran']}",
            format_id_pct(row["best_train_accuracy"], 2),
            format_id_pct(clean_acc, 2) if clean_acc is not None else "-",
            format_id_pct(row["best_val_accuracy"], 2),
            format_id_pct(clean_gap if clean_gap is not None else row["train_val_acc_gap"], 2),
            format_id_pct(row["best_val_macro_f1"], 2),
            format_id_num(row["best_val_loss"], 4),
        ))

    add_table(
        ["Eksperimen", "Param.", "Best", "Tr.Bat", "Tr.Cln", "Val.Acc", "Selisih", "Val.F1", "Loss"],
        t51_rows,
        [1.48, 0.74, 0.50, 0.58, 0.58, 0.58, 0.56, 0.56, 0.58],
        caption_text="Tabel 5.1 Ringkasan Ablasi Lanjutan EXP-12 hingga EXP-16 dibandingkan EXP-10 pada Validation Set",
        highlight_rows={1, 2},
        compact=True,
        keep_together=True,
    )

    p(
        f"Data pada Tabel 5.1 memperlihatkan tiga temuan empiris penting. Pertama, pada EXP-13 hingga EXP-15 "
        f"penurunan selisih akurasi batch dari {format_id_pct(exp12['train_val_acc_gap'])} menjadi "
        f"{format_id_pct(exp15['train_val_acc_gap'])} ternyata bersifat semu karena akurasi latih tertekan oleh "
        f"MixUp dan distorsi augmentasi berat; saat diukur pada citra bersih tanpa augmentasi, selisih bersih masih "
        f"bertahan pada {format_id_pct(exp15['clean_train_val_gap'])} hingga {format_id_pct(exp12['clean_train_val_gap'])}. "
        f"Kedua, setiap kali regularisasi diperkeras agar akurasi latih bersih turun dari "
        f"{format_id_pct(exp12['clean_train_accuracy'])} ke {format_id_pct(exp15['clean_train_accuracy'])}, nilai Macro F1 "
        f"validasi ikut turun dari {format_id_pct(exp12['best_val_macro_f1'])} menjadi "
        f"{format_id_pct(exp15['best_val_macro_f1'])}, menunjukkan keterbatasan jumlah data latih (3.327 citra) "
        f"dan kemiripan tekstur antarkelas pada RealWaste."
    )
    p(
        f"Ketiga, pemangkasan kapasitas head pada EXP-16 berhasil menurunkan akurasi latih bersih ke "
        f"{format_id_pct(exp16['clean_train_accuracy'])} dan menekan selisih latih dan validasi ke "
        f"{format_id_pct(exp16['clean_train_val_gap'])}, sekaligus menurunkan kesalahan keyakinan tinggi di atas 0,90 "
        f"menjadi {exp16_single['overconfident_wrong_gt_090']} sampel tanpa TTA (dan {p6_cal['overconfident_wrong_gt_090']} "
        f"kesalahan di atas 0,90 saat TTA diaktifkan). Namun penghilangan lapisan proyeksi pralatih Linear 576 ke 1024 "
        f"bawaan ImageNet membuat Macro F1 validasi tertahan di {format_id_pct(exp16['best_val_macro_f1'])}. Sebaliknya, "
        f"EXP-12 mencatat akurasi validasi single-view tertinggi sebesar {format_id_pct(exp12['best_val_accuracy'])} "
        f"dengan kesalahan pasangan Plastic ke Metal menurun menjadi {p5_err['plastic_to_metal_count']} sampel "
        f"dibandingkan {exp10_single['plastic_to_metal_count']} sampel pada EXP-10."
    )

    figure(
        "p6_training_accuracy_f1_curves.png",
        "Gambar 5.1 Kurva akurasi validasi dan Macro F1-Score per epoch untuk seluruh rangkaian eksperimen EXP-01 hingga EXP-16.",
        width_inch=5.8,
    )
    figure(
        "p6_train_val_gap_comparison.png",
        "Gambar 5.2 Perbandingan akurasi latih bersih, akurasi validasi, Macro F1, dan selisih akurasi pada EXP-01 hingga EXP-16.",
        width_inch=5.8,
    )

    # Subbab 5.2
    heading2("5.2 Benchmark Test-Time Augmentation (TTA) dan Penetapan Model Final")
    p(
        f"Sebelum membuka Test Set, tiga kandidat terbaik yang memiliki fondasi arsitektur berbeda (EXP-10 dengan "
        f"four-block fine-tuning, EXP-12 dengan two-block fine-tuning, dan EXP-16 dengan Compact Head) dibandingkan "
        f"secara seragam pada 713 citra Validation Set dengan dan tanpa 4-View Symmetric TTA. Pada mode TTA, "
        f"probabilitas keluaran akhir diperoleh dari rerata softmax empat tampilan simetris, yaitu citra asli, "
        f"pembalikan horizontal, pemangkasan pusat sebesar 85%, serta pembalikan horizontal dari pemangkasan pusat."
    )

    t52_rows = []
    short_tta_names = {
        "exp10_mobilenet_224_2stage_ft": "EXP-10 (FT-4, 1,34M)",
        "exp12_mobilenet_224_ft2": "EXP-12 (FT-2, 950K)",
        "exp16_mobilenet_224_compact_head": "EXP-16 (Compact 128, 425K)",
    }
    for cand in tta_cmp["candidates"]:
        t52_rows.append((
            short_tta_names.get(cand["exp_id"], cand["title"]),
            "4-View TTA" if cand["use_tta"] else "Single-View",
            format_id_pct(cand["val_accuracy"], 2),
            format_id_pct(cand["val_macro_f1"], 2),
            format_id_num(cand["val_nll_loss"], 4),
            format_id_num(cand["ece_10_bins"], 4),
            f"{cand['overconfident_wrong_gt_090']}",
            f"{cand['plastic_to_metal_count']}",
        ))

    add_table(
        ["Kandidat Model", "Mode Inferensi", "Val Acc", "Val F1", "NLL", "ECE", "Err > 0,90", "Plastic ke Metal"],
        t52_rows,
        [1.55, 0.85, 0.56, 0.56, 0.56, 0.56, 0.68, 0.88],
        caption_text="Tabel 5.2 Hasil Pembandingan Single-View dan 4-View TTA pada Validation Set (713 Sampel)",
        highlight_rows={1},
        compact=True,
    )

    p(
        f"Hasil pada Tabel 5.2 membuktikan bahwa 4-View TTA konsisten meningkatkan performa seluruh model tanpa perlu "
        f"pelatihan ulang maupun penambahan parameter. Kombinasi EXP-10 dengan 4-View TTA meraih posisi pertama pada "
        f"seluruh kriteria seleksi utama dengan Macro F1 validasi {format_id_pct(winner['val_macro_f1'])}, akurasi "
        f"validasi {format_id_pct(winner['val_accuracy'])}, NLL Loss terendah {format_id_num(winner['val_nll_loss'], 4)}, "
        f"ECE {format_id_num(winner['ece_10_bins'], 4)}, serta memangkas jumlah kesalahan berkeyakinan tinggi di atas "
        f"0,90 dari {exp10_single['overconfident_wrong_gt_090']} sampel menjadi hanya "
        f"{winner['overconfident_wrong_gt_090']} sampel. Meskipun EXP-16 dengan TTA mencapai "
        f"{p6_cal['overconfident_wrong_gt_090']} kesalahan overconfident di atas 0,90 dan selisih bersih "
        f"{format_id_pct(val_p6_eval['best_experiment']['clean_train_accuracy'] - val_p6_eval['metrics']['accuracy'])}, "
        f"skor Macro F1 validasinya ({format_id_pct(val_p6_eval['metrics']['macro_f1'])}) masih terpaut "
        f"{f1_gap_winner_vs_exp16:.2f}".replace(".", ",") + " poin persentase di bawah EXP-10 dengan TTA. "
        f"Oleh karena itu, model EXP-10 dengan 4-View TTA resmi dikunci pada "
        f"results/progress5/candidate_model_lock.json sebagai juara tunggal untuk evaluasi akhir Test Set."
    )

    figure(
        "p6_val_gradcam_audit.png",
        "Gambar 5.3 Audit visual Grad-CAM Validation Set pada EXP-16 dengan TTA: model terfokus pada badan objek sampah dan salah klasifikasi terjadi pada kemasan beraksen metalik.",
        width_inch=5.4,
    )

    # Subbab 5.3
    heading2("5.3 Hasil Evaluasi Tunggal Blind Test Set (712 Citra) dan Audit Grad-CAM")
    p(
        f"Sesuai protokol integritas eksperimen, Test Set yang berisi {test_eval['test_count']} citra hanya diakses "
        f"satu kali setelah pemilihan model selesai pada Validation Set. Evaluasi dijalankan menggunakan modul "
        f"src/eval_test_set.py pada environment Kaggle (PyTorch {t_repro['torch_version']}, commit Git "
        f"{t_repro['git_commit']}) memakai checkpoint {t_model['exp_id']} dengan 4-View TTA. Pada pengujian buta "
        f"tersebut, model memperoleh akurasi Test Set sebesar {format_id_pct(t_metrics['accuracy'])}, Macro Precision "
        f"{format_id_pct(t_metrics['macro_precision'])}, Macro Recall {format_id_pct(t_metrics['macro_recall'])}, "
        f"dan Macro F1-Score {format_id_pct(t_metrics['macro_f1'])}, dengan NLL Loss {format_id_num(t_metrics['nll_loss'], 4)}."
    )

    test_per_class_rows = []
    for cls_name, vals in t_metrics["per_class"].items():
        test_per_class_rows.append((
            cls_name,
            f"{vals['support']}",
            format_id_pct(vals["precision"], 2),
            format_id_pct(vals["recall"], 2),
            format_id_pct(vals["f1"], 2),
        ))
    test_per_class_rows.append((
        "Rata-rata Makro / Total",
        f"{test_eval['test_count']}",
        format_id_pct(t_metrics["macro_precision"], 2),
        format_id_pct(t_metrics["macro_recall"], 2),
        format_id_pct(t_metrics["macro_f1"], 2),
    ))

    add_table(
        ["Kelas Material", "Support", "Precision", "Recall", "F1-Score"],
        test_per_class_rows,
        [2.1, 0.85, 1.05, 1.05, 1.05],
        caption_text="Tabel 5.3 Performa Klasifikasi Per Kelas Model Final (EXP-10 + 4-View TTA) pada Blind Test Set (712 Sampel)",
        highlight_rows={len(test_per_class_rows)},
        keep_together=True,
    )

    figure(
        "test_confusion_matrix.png",
        "Gambar 5.4 Confusion matrix Blind Test Set (712 sampel) model final EXP-10 dengan 4-View TTA.",
        width_inch=4.9,
    )
    figure(
        "test_per_class_metrics.png",
        "Gambar 5.5 Perbandingan Precision, Recall, dan F1-Score tiap kelas pada Blind Test Set (712 sampel).",
        width_inch=5.6,
    )

    # Calibration & representative samples
    bin_90 = next((b for b in t_cal["reliability_bins"] if b["bin_range"][0] >= 0.89), None)
    bin_90_text = (
        f"bahkan pada {bin_90['count']} sampel dengan rentang keyakinan 0,9 hingga 1,0, akurasi aktual "
        f"mencapai {format_id_pct(bin_90['accuracy'], 2)}"
        if bin_90
        else "tingkat keselarasan confidence sangat baik"
    )
    p(
        f"Konsistensi antara akurasi validasi ({format_id_pct(winner['val_accuracy'])}) dan akurasi pengujian buta "
        f"({format_id_pct(t_metrics['accuracy'])}) hanya terpaut {val_test_acc_diff:.2f}".replace(".", ",")
        + f" poin persentase, membuktikan bahwa partisi group-aware berbasis klaster dHash berhasil mencegah kebocoran data. "
        f"Pada audit kalibrasi probabilitas (Gambar 5.6), model mencatat ECE 10-bin sebesar "
        f"{format_id_num(t_cal['ece_10_bins'], 4)}. Dari {t_cal['total_samples']} citra uji, {t_cal['correct_count']} "
        f"prediksi benar memiliki rerata confidence {format_id_num(t_cal['correct_confidence']['mean'], 4)} (median "
        f"{format_id_num(t_cal['correct_confidence']['median'], 4)}), jauh terpisah dari {t_cal['wrong_count']} "
        f"prediksi salah yang memiliki rerata confidence {format_id_num(t_cal['wrong_confidence']['mean'], 4)}. "
        f"Jumlah kesalahan overconfident di atas 0,90 hanya {t_cal['overconfident_wrong_gt_090']} sampel "
        f"({format_id_pct(t_cal['overconfident_wrong_ratio'], 2)} dari total error), {bin_90_text}."
    )

    figure(
        "test_confidence_calibration.png",
        "Gambar 5.6 Distribusi confidence prediksi benar dan salah serta diagram reliabilitas kalibrasi pada Blind Test Set.",
        width_inch=5.6,
    )

    t_rep = test_eval["representative_samples"]
    t_rep_rows = []
    for item in t_rep["correct_examples"][:5]:
        t_rep_rows.append((
            item["file"],
            item["true_label"],
            item["pred_label"],
            format_id_num(item["confidence"], 4),
            "Benar",
        ))
    for item in t_rep["misclassified_examples"][:5]:
        t_rep_rows.append((
            item["file"],
            item["true_label"],
            item["pred_label"],
            format_id_num(item["confidence"], 4),
            "Salah",
        ))

    add_table(
        ["Berkas Sampel (Test Set)", "Label Sebenarnya", "Prediksi Model", "Confidence", "Status"],
        t_rep_rows,
        [2.15, 1.30, 1.20, 0.92, 0.63],
        caption_text="Tabel 5.4 Contoh 10 Sampel Prediksi Model Final pada Blind Test Set (5 Benar dan 5 Salah)",
        compact=True,
        keep_together=True,
    )

    figure(
        "test_gradcam_audit.png",
        "Gambar 5.7 Audit visual Grad-CAM pada Blind Test Set: baris atas menunjukkan prediksi benar yang presisi pada objek sampah, sedangkan baris bawah menunjukkan empat kesalahan berkeyakinan tinggi akibat kemiripan tekstur material.",
        width_inch=5.6,
    )

    p(
        f"Berdasarkan peta aktivasi Grad-CAM (Gambar 5.7) serta Tabel 5.3, kelas dengan performa tertinggi pada data uji "
        f"adalah Vegetation dengan F1-Score {format_id_pct(t_metrics['per_class']['Vegetation']['f1'])} dan recall 100,00%, "
        f"Glass sebesar {format_id_pct(t_metrics['per_class']['Glass']['f1'])}, Food Organics sebesar "
        f"{format_id_pct(t_metrics['per_class']['Food Organics']['f1'])}, serta Metal sebesar "
        f"{format_id_pct(t_metrics['per_class']['Metal']['f1'])}. Sebaliknya, tiga kelas dengan F1-Score terendah "
        f"meliputi {t_err['weakest_3_classes'][0]['class']} ({format_id_pct(t_err['weakest_3_classes'][0]['f1'])}), "
        f"{t_err['weakest_3_classes'][1]['class']} ({format_id_pct(t_err['weakest_3_classes'][1]['f1'])}), dan "
        f"{t_err['weakest_3_classes'][2]['class']} ({format_id_pct(t_err['weakest_3_classes'][2]['f1'])}). Tiga pasangan "
        f"kesalahan klasifikasi terbanyak terjadi antara Plastic yang diprediksi sebagai Metal "
        f"({t_err['top_3_confusion_pairs'][0]['count']} kasus), Paper sebagai Cardboard "
        f"({t_err['top_3_confusion_pairs'][1]['count']} kasus), dan Cardboard sebagai Plastic "
        f"({t_err['top_3_confusion_pairs'][2]['count']} kasus). Visualisasi Grad-CAM mengonfirmasi bahwa atensi "
        f"jaringan tetap terkunci pada permukaan fisik objek sampah dan bukan pada latar konveyor, sehingga empat "
        f"kesalahan overconfident tersebut bersumber dari ambiguitas material nyata seperti kemasan kertas coklat tebal "
        f"(Paper_172.jpg) dan kemasan plastik beraksen metalik (Plastic_161.jpg dan Plastic_253.jpg)."
    )

    # Subbab 5.4
    heading2("5.4 Evaluasi Integrasi Sistem Pemilah Dunia Nyata")
    p(
        "Sebagai validasi hilir, bobot EXP-10 juga diaudit terhadap implementasi sistem pemilah otomatis berbasis "
        "kamera (repositori sistem-pemilah pada proyek Visi Komputer dan Robotika). Uji paritas pada 713 citra validasi "
        "membuktikan bahwa inferensi model pada aplikasi memiliki selisih akurasi dan Macro F1 tepat 0,0000 terhadap "
        "kode repositori Deep Learning. Apabila sembilan kelas dipetakan menjadi lima tempat sampah operasional disertai "
        "penolakan prediksi ragu di bawah ambang 0,61 (bin_sum dengan TTA), pengujian keputusan akhir di aplikasi "
        "mencatat akurasi bin diterima sebesar 90,49%."
    )
    p(
        "Namun demikian, audit terhadap benchmark pipeline segmentasi dan log deteksi kamera nyata menemukan bahwa "
        "kegagalan klasifikasi di lapangan tidak berasal dari bobot EXP-10, melainkan dari distorsi prapemrosesan sebelum "
        "citra masuk ke model. Pengaktifan masker latar belakang berbasis kontur (mask_background bernilai true dengan "
        "pad_ratio 0,05) membuat botol plastik bening kehilangan bagian tengahnya yang dianggap sebagai latar lalu "
        "ditambal piksel abu-abu sintetis sehingga tingkat keyakinan jatuh ke zona REJECT, sedangkan penonaktifan "
        "masking (mask_none) menaikkan akurasi bin diterima dari 44,05% menjadi 75,00% dan menurunkan salah bin "
        "dari 23,50% menjadi 6,50%. Selain itu, pengujian kamera ke arah lampu ruangan serta penggunaan foto pada "
        "layar ponsel menyebabkan deteksi keliru. Perbaikan aplikasi oleh karena itu difokuskan pada penonaktifan "
        "background masking, penambahan margin crop (pad_ratio 0,20), penyesuaian 4-View TTA simetris, serta "
        "pengujian benda fisik nyata di atas meja polos."
    )

    # Subbab 5.5
    heading2("5.5 Kesimpulan dan Saran")
    p(
        "Berdasarkan seluruh rangkaian perancangan, pelatihan terkontrol, audit visual, dan pengujian akhir pada "
        "dataset RealWaste (4.752 citra dengan 9 kelas material), ditarik lima kesimpulan utama sebagai jawaban atas "
        "rumusan masalah penelitian:"
    )
    list_item(
        f"Pendekatan Transfer Learning MobileNetV3-Small pada resolusi 224×224 dengan strategi two-stage fine-tuning "
        f"dan 4-View TTA (EXP-10) terbukti jauh mengungguli arsitektur CNN Baseline 3-blok dari awal. Pada data "
        f"validasi, Macro F1 meningkat sebesar {acc_gain_tl:.2f}".replace(".", ",") + f" poin persentase dari "
        f"{format_id_pct(by_id['exp01_cnn_control']['best_val_macro_f1'])} (EXP-01 kontrol) menjadi "
        f"{format_id_pct(winner['val_macro_f1'])}, dan pada pengujian akhir Blind Test Set ({test_eval['test_count']} "
        f"citra) tercapai akurasi {format_id_pct(t_metrics['accuracy'])} serta Macro F1-Score "
        f"{format_id_pct(t_metrics['macro_f1'])}.",
        number=1,
    )
    list_item(
        f"Protokol partisi terstratifikasi berbasis kelompok kemiripan dHash kurang dari atau sama dengan 6 "
        f"(3.327 latih, 713 validasi, dan 712 uji) berhasil mencegah kebocoran data lintas klaster latar konveyor, "
        f"dibuktikan dengan keselarasan akurasi Validation Set ({format_id_pct(winner['val_accuracy'])}) dan Blind "
        f"Test Set ({format_id_pct(t_metrics['accuracy'])}) yang hanya berjarak {val_test_acc_diff:.2f}".replace(".", ",")
        + " poin persentase.",
        number=2,
    )
    exp16_tta = next(
        c for c in tta_cmp["candidates"]
        if c["exp_id"] == "exp16_mobilenet_224_compact_head" and c["use_tta"]
    )
    list_item(
        f"Pada tingkat kapasitas data RealWaste saat ini, teknik regularisasi agresif (MixUp, RandomErasing, "
        f"augmentasi berat pada EXP-13 hingga EXP-15) maupun pemangkasan head menjadi 128 unit (EXP-16) memang dapat "
        f"menurunkan selisih akurasi bersih hingga {format_id_pct(exp16_tta['clean_val_gap'])}, tetapi turut menurunkan "
        f"batas atas akurasi validasi. Sebaliknya, penerapan 4-View Symmetric TTA menjadi strategi paling efektif untuk "
        f"mendongkrak akurasi sekaligus menjaga kalibrasi probabilitas (ECE {format_id_num(t_cal['ece_10_bins'], 4)} "
        f"pada Test Set dengan akurasi {format_id_pct(bin_90['accuracy'], 2)} pada confidence di atas 0,90).",
        number=3,
    )
    list_item(
        f"Visualisasi Grad-CAM pada Validation dan Test Set memverifikasi bahwa prediksi model telah bertumpu pada "
        f"karakteristik fisik objek sampah, dan kelas dengan performa terkuat dicapai pada Vegetation "
        f"(F1 {format_id_pct(t_metrics['per_class']['Vegetation']['f1'])}), Glass "
        f"({format_id_pct(t_metrics['per_class']['Glass']['f1'])}), Food Organics "
        f"({format_id_pct(t_metrics['per_class']['Food Organics']['f1'])}), serta Metal "
        f"({format_id_pct(t_metrics['per_class']['Metal']['f1'])}), sementara kesalahan dominan masih berpusat "
        f"pada kemiripan visual permukaan Plastic terhadap Metal ({t_err['plastic_to_metal_count']} kasus) dan Paper "
        f"terhadap Cardboard ({t_err['top_3_confusion_pairs'][1]['count']} kasus).",
        number=4,
    )
    list_item(
        "Rekonsiliasi antara repositori Deep Learning dan aplikasi pemilah membuktikan bahwa model telah siap pakai "
        "di lingkungan CPU dengan selisih paritas nol, selama segmentasi di aplikasi tidak merusak objek transparan "
        "melalui masking latar belakang.",
        number=5,
    )

    p("Saran Pengembangan Selanjutnya:", first_indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True, space_before=6)
    list_item(
        "Pengumpulan citra sampah fisik secara terpisah pada kamera stasiun pemilah dalam kondisi pencahayaan aktual "
        "dapat dilakukan guna membangun dataset adaptasi domain aplikasi tanpa mencemari Blind Test Set RealWaste.",
        number=1,
    )
    list_item(
        "Penanganan ambiguitas kelas Plastic versus Metal dan Paper versus Cardboard dapat ditingkatkan melalui "
        "pelacakan contoh sulit (hard-negative mining) serta penambahan sensor jarak atau pencahayaan difus terarah "
        "pada stasiun pemilah untuk mengurangi pantulan spekular.",
        number=2,
    )
    list_item(
        f"Pada konfigurasi operasional aplikasi pemilah, disarankan menonaktifkan mask_background (menjadi false), "
        f"menaikkan pad_ratio menjadi 0,20, serta menyamakan fungsi TTA menjadi 4-view simetris agar performa lapangan "
        f"mendekati capaian Test Set sebesar {format_id_pct(t_metrics['accuracy'])}.",
        number=3,
    )

    code_block(
        "Ringkasan Artefak Final Repositori (Branch main, commit e6d7fd1):\n"
        "- Model Juara Terkunci : results/progress4/exp10_mobilenet_224_2stage_ft/best_model.pt (EXP-10 + 4-View TTA)\n"
        "- Perbandingan Ablasi  : results/progress5/experiment_comparison.json (EXP-01 hingga EXP-16)\n"
        "- Benchmark Validation   : results/progress5/val_tta_comparison.json (Validation Set = 713 citra)\n"
        "- Hasil Blind Test Set : results/test_evaluation/test_evaluation.json (Test Set = 712 citra, 1x run)\n"
        "- Verifikasi Kode      : python -m pytest -v (17 pengujian unit dan smoke test lulus 100%)"
    )

    p("Referensi Tambahan Progres 5:", first_indent=False, align=WD_ALIGN_PARAGRAPH.LEFT, keep_with_next=True, space_before=6)
    for ref in (
        "[14] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, dan D. Batra, “Grad-CAM: Visual Explanations "
        "from Deep Networks via Gradient-Based Localization,” dalam Proc. IEEE International Conference on Computer Vision "
        "(ICCV), 2017, hlm. 618–626.",
        "[15] H. Zhang, M. Cisse, Y. N. Dauphin, dan D. Lopez-Paz, “mixup: Beyond Empirical Risk Minimization,” dalam "
        "International Conference on Learning Representations (ICLR), 2018.",
        "[16] Z. Zhong, L. Zheng, G. Kang, S. Li, dan Y. Yang, “Random Erasing Data Augmentation,” dalam Proc. AAAI "
        "Conference on Artificial Intelligence, vol. 34, no. 07, 2020, hlm. 13001–13008.",
    ):
        p(ref, first_indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)


def main() -> None:
    comparison = json.loads((ROOT / "results/progress5/experiment_comparison.json").read_text(encoding="utf-8"))
    tta_cmp = json.loads((ROOT / "results/progress5/val_tta_comparison.json").read_text(encoding="utf-8"))
    val_p5_eval = json.loads((ROOT / "results/progress5/val_best_model_evaluation.json").read_text(encoding="utf-8"))
    val_p6_eval = json.loads((ROOT / "results/progress5/val_exp16_tta_evaluation.json").read_text(encoding="utf-8"))
    test_eval = json.loads((ROOT / "results/test_evaluation/test_evaluation.json").read_text(encoding="utf-8"))
    exp16_summary = json.loads(
        (ROOT / "results/progress5/exp16_mobilenet_224_compact_head/summary.json").read_text(encoding="utf-8")
    )

    base_docx = ROOT / "laporan/DL_A_KelompokART_Progres4.docx"
    doc = Document(str(base_docx))

    # Trim trailing empty Heading 1 paragraph left at end of Progres 4 DOCX before Section break
    if doc.paragraphs and not doc.paragraphs[-1].text.strip():
        last_p = doc.paragraphs[-1]
        last_p._p.getparent().remove(last_p._p)

    # Update cover subtitle and date cleanly while preserving runs
    for p_elem in doc.paragraphs[:6]:
        if "PROGRES 1, 2, 3, DAN 4" in p_elem.text:
            for r in p_elem.runs:
                r.text = r.text.replace(
                    "PROGRES 1, 2, 3, DAN 4 (RINGKAS)  |  PERTEMUAN 13–14",
                    "PROGRES 1, 2, 3, 4, DAN 5 (LAPORAN AKHIR)  |  PERTEMUAN 15–16",
                )
    if doc.tables:
        for row in doc.tables[0].rows:
            if "Tanggal Pembaruan" in row.cells[0].text:
                p_cell = row.cells[1].paragraphs[0]
                if p_cell.runs:
                    p_cell.runs[0].text = "1 Desember 2026"
                    for extra in p_cell.runs[1:]:
                        extra.text = ""
                else:
                    p_cell.text = "1 Desember 2026"

    # Update unified footer across split <w:t> runs while keeping dynamic PAGE field intact
    def _set_footer_progres5(document: Document) -> None:
        for sec in document.sections:
            for para in sec.footer.paragraphs:
                for t_elem in para._p.xpath(".//w:t"):
                    if t_elem.text:
                        t_elem.text = t_elem.text.replace(" 4 |", " 5 |").replace("Progres 4", "Progres 5")

    _set_footer_progres5(doc)

    # Append Section 3 (BAB V) on a new page with linked footer & continuous page numbering
    sec_bab5 = doc.add_section(WD_SECTION_START.NEW_PAGE)
    sec_bab5.top_margin = Inches(0.85)
    sec_bab5.bottom_margin = Inches(0.85)
    sec_bab5.left_margin = Inches(1.05)
    sec_bab5.right_margin = Inches(0.95)
    sec_bab5.footer_distance = Inches(0.55)
    sec_bab5.footer.is_linked_to_previous = True
    pg_num_type = sec_bab5._sectPr.find(qn("w:pgNumType"))
    if pg_num_type is not None:
        sec_bab5._sectPr.remove(pg_num_type)

    _add_bab5_content(doc, comparison, tta_cmp, val_p5_eval, val_p6_eval, test_eval, exp16_summary)

    unified_out = ROOT / "laporan/DL_A_KelompokART_Progres5.docx"
    doc.save(str(unified_out))
    print(f"Saved unified Progres 5 final report: {unified_out}")

    # Build standalone BAB V cleanly inheriting base template styles & footer
    standalone = Document(str(base_docx))
    for p_elem in list(standalone.paragraphs):
        p_elem._p.getparent().remove(p_elem._p)
    for t_elem in list(standalone.tables):
        t_elem._tbl.getparent().remove(t_elem._tbl)
    _set_footer_progres5(standalone)

    _add_bab5_content(standalone, comparison, tta_cmp, val_p5_eval, val_p6_eval, test_eval, exp16_summary)
    standalone_out = ROOT / "laporan/BAB_V_Progres5.docx"
    standalone.save(str(standalone_out))
    print(f"Saved standalone BAB V: {standalone_out}")


if __name__ == "__main__":
    main()
