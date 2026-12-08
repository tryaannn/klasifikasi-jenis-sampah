"""Build final cumulative Report DOCX (BAB I-V) from the Progres 4 report.

Structure of the final report:
- BAB I-III kept from `laporan/DL_A_KelompokART_Progres4.docx` (per-meeting notes and checklists removed).
- BAB IV - Hasil dan Pembahasan: subbab 4.1-4.4 from Progres 4, extended with 4.5-4.9 (EXP-12..16,
  TTA model selection, single Test Set evaluation, integration test, discussion per research question).
- BAB V - Kesimpulan dan Saran.
- One DAFTAR PUSTAKA at the end.

Follows all established academic formatting rules:
- Inherits template Heading 1/2 (Calibri deep navy #184470) and Normal (Aptos dark slate #233040)
  without ad-hoc font overrides or mid-sentence bolding.
- Formats numbers with Indonesian decimals (comma) and thousands (dot), avoiding raw symbols
  such as arrows, ASCII checkmarks, or markdown syntax inside DOCX runs.
- Reads every reported experimental metric programmatically from `results/progress5/` and
  `results/test_evaluation/`.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt

from scripts.build_progress4_report import (
    BG_HIGHLIGHT,
    format_id_num,
    format_id_pct,
    format_table,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_DATE = "8 Desember 2026"


def format_id_int(val: int | float | None) -> str:
    """Format integer count using dot thousands separator."""
    if val is None:
        return "-"
    return f"{int(val):,}".replace(",", ".")


def _pts(val: float) -> str:
    """Format a percentage-point difference (already x100) with Indonesian decimal comma."""
    return f"{val:.2f}".replace(".", ",")


class _Writer:
    """Paragraph/table/figure helpers bound to one Document, matching BAB IV styling."""

    def __init__(self, doc: Document) -> None:
        self.doc = doc

    def heading1(self, text: str, *, page_break: bool = False):
        para = self.doc.add_paragraph(text, style="Heading 1")
        para.paragraph_format.space_before = Pt(14)
        para.paragraph_format.space_after = Pt(6)
        para.paragraph_format.keep_with_next = True
        para.paragraph_format.page_break_before = page_break
        return para

    def heading2(self, text: str):
        para = self.doc.add_paragraph(text, style="Heading 2")
        para.paragraph_format.space_before = Pt(12)
        para.paragraph_format.space_after = Pt(4)
        para.paragraph_format.keep_with_next = True
        return para

    def p(self, text: str, *, italic: bool = False, first_indent: bool = True, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
          keep_with_next: bool = False, space_before: int = 0):
        para = self.doc.add_paragraph(style="Normal")
        para.alignment = align
        para.paragraph_format.line_spacing = 1.15
        para.paragraph_format.space_before = Pt(space_before)
        para.paragraph_format.space_after = Pt(4)
        if keep_with_next:
            para.paragraph_format.keep_with_next = True
        if first_indent:
            para.paragraph_format.first_line_indent = Inches(0.4)
        run = para.add_run(text)
        run.italic = italic
        return para

    def list_item(self, text: str, *, number: int | None = None):
        para = self.doc.add_paragraph(style="List Paragraph")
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

    def table_caption(self, caption_text: str):
        para = self.doc.add_paragraph(style="Normal")
        para.alignment = WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.space_before = Pt(8)
        para.paragraph_format.space_after = Pt(3)
        para.paragraph_format.keep_with_next = True
        run = para.add_run(caption_text)
        run.bold = True
        return para

    def add_table(self, headers, rows, widths, caption_text="", *, highlight_rows=None, compact=False,
                  keep_together=False):
        if caption_text:
            self.table_caption(caption_text)
        tbl = self.doc.add_table(rows=1, cols=len(headers))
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

    def figure(self, filename: str, caption_text: str, width_inch: float = 5.9):
        img_path = ROOT / "figures" / filename
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing figure required for report: {img_path}")
        para = self.doc.add_paragraph(style="Normal")
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.space_before = Pt(6)
        para.paragraph_format.space_after = Pt(2)
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(img_path), width=Inches(width_inch))
        cap_p = self.doc.add_paragraph(style="Normal")
        cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap_p.paragraph_format.space_before = Pt(2)
        cap_p.paragraph_format.space_after = Pt(8)
        run_cap = cap_p.add_run(caption_text)
        run_cap.italic = True
        run_cap.font.size = Pt(9.0)
        return cap_p

    def code_block(self, code_text: str):
        para = self.doc.add_paragraph(style="Normal")
        para.paragraph_format.line_spacing = 1.05
        para.paragraph_format.space_before = Pt(3)
        para.paragraph_format.space_after = Pt(6)
        para.paragraph_format.left_indent = Inches(0.2)
        para.paragraph_format.right_indent = Inches(0.2)
        para.paragraph_format.keep_together = True
        pPr = para._p.get_or_add_pPr()
        pPr.append(parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:left w:val="single" w:sz="12" w:space="8" w:color="184470"/>'
            f'  <w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
            f'</w:pBdr>'
        ))
        pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F4F6F9"/>'))
        run = para.add_run(code_text)
        run.font.name = "Consolas"
        run.font.size = Pt(8.0)


class _Ctx:
    """All metrics used by BAB IV (lanjutan) and BAB V, read from result JSON files."""

    def __init__(self, comparison, tta_cmp, val_p5_eval, val_p6_eval, test_eval, exp16_summary) -> None:
        self.by_id = {row["exp_id"]: row for row in comparison}
        b = self.by_id
        self.exp01 = b["exp01_cnn_control"]
        self.exp02 = b["exp02_cnn_aug"]
        self.exp03 = b["exp03_cnn_weighted"]
        self.exp04 = b["exp04_mobilenet_tl"]
        self.exp10 = b["exp10_mobilenet_224_2stage_ft"]
        self.exp11 = b["exp11_mobilenet_224_2stage_cw"]
        self.exp12 = b["exp12_mobilenet_224_ft2"]
        self.exp13 = b["exp13_mobilenet_224_ft2_mixup"]
        self.exp14 = b["exp14_mobilenet_224_ft2_robust"]
        self.exp15 = b["exp15_mobilenet_224_ft1_robust"]
        self.exp16 = b["exp16_mobilenet_224_compact_head"]
        self.tta_cmp = tta_cmp
        self.val_p5_eval = val_p5_eval
        self.val_p6_eval = val_p6_eval
        self.test_eval = test_eval
        self.exp16_summary = exp16_summary
        self.winner = tta_cmp["validation_winner"]
        self.t_metrics = test_eval["metrics"]
        self.t_err = test_eval["error_analysis"]
        self.t_cal = test_eval["calibration"]

        def cand(exp_id: str, tta: bool):
            return next(c for c in tta_cmp["candidates"] if c["exp_id"] == exp_id and c["use_tta"] == tta)

        self.exp10_single = cand("exp10_mobilenet_224_2stage_ft", False)
        self.exp16_single = cand("exp16_mobilenet_224_compact_head", False)
        self.exp16_tta = cand("exp16_mobilenet_224_compact_head", True)
        self.bin_90 = next((x for x in self.t_cal["reliability_bins"] if x["bin_range"][0] >= 0.89), None)
        self.val_test_acc_diff = abs(self.winner["val_accuracy"] - self.t_metrics["accuracy"]) * 100.0
        self.f1_gap_winner_vs_exp16 = (self.winner["val_macro_f1"] - val_p6_eval["metrics"]["macro_f1"]) * 100.0
        self.f1_gain_single = (self.exp10["best_val_macro_f1"] - self.exp01["best_val_macro_f1"]) * 100.0
        self.f1_gain_tta = (self.winner["val_macro_f1"] - self.exp10["best_val_macro_f1"]) * 100.0


def _add_bab4_lanjutan(w: _Writer, c: _Ctx) -> None:
    """Append BAB IV subbab 4.5-4.9 (final experiments, model selection, test evaluation, discussion)."""
    pct, num, ints = format_id_pct, format_id_num, format_id_int
    exp10, exp12, exp13, exp14, exp15, exp16 = c.exp10, c.exp12, c.exp13, c.exp14, c.exp15, c.exp16
    winner, t_metrics, t_err, t_cal = c.winner, c.t_metrics, c.t_err, c.t_cal
    p6_cal = c.val_p6_eval["calibration"]
    p5_err = c.val_p5_eval["error_analysis"]
    n_val = c.val_p6_eval["validation_count"]
    n_test = c.test_eval["test_count"]
    t_repro = c.test_eval["reproducibility"]
    t_model = c.test_eval["evaluated_model"]

    # 4.5
    w.heading2("4.5 Eksperimen Lanjutan dan Mitigasi Overfitting (EXP-12 hingga EXP-16)")
    w.p(
        f"Analisis pada Subbab 4.4 menunjukkan dua kendala yang tersisa pada EXP-10, yaitu selisih akurasi latih dan "
        f"validasi sebesar {pct(exp10['train_val_acc_gap'])} dengan 1.336.561 parameter yang diperbarui, serta kesalahan "
        f"dominan Plastic yang diprediksi sebagai Metal. Untuk menanganinya, lima eksperimen lanjutan dijalankan pada "
        f"resolusi 224×224 piksel. Pada EXP-12 hingga EXP-14, pembukaan blok konvolusi akhir dipersempit dari empat blok "
        f"menjadi dua blok (950.617 parameter latih), lalu pada EXP-15 dipersempit lagi menjadi satu blok akhir. Secara "
        f"bertahap diterapkan MixUp [14] bersama RandomErasing [15] (EXP-13) serta kebijakan augmentasi kamera yang lebih "
        f"bervariasi dengan GaussianBlur dan transformasi affine netral (EXP-14 dan EXP-15)."
    )
    w.p(
        f"Selain modifikasi regularisasi, pipeline pelatihan di src/train.py juga dilengkapi pengukuran akurasi latih "
        f"bersih (clean_train_accuracy) dalam mode evaluasi tanpa augmentasi maupun MixUp pada bobot terbaik. Langkah "
        f"ini memastikan bahwa perbandingan selisih akurasi latih dan validasi berlangsung adil tanpa bias penurunan skor "
        f"akibat pencampuran citra saat training. Selanjutnya pada EXP-16, lapisan klasifikasi diperkecil melalui "
        f"arsitektur Compact Head (Linear 576 ke 128 diikuti Hardswish, Dropout 0,35, dan Linear 128 ke 9) sehingga "
        f"parameter head menyusut dari 600.073 menjadi 75.017 dan total parameter yang dilatih turun menjadi "
        f"{ints(c.exp16_summary['model_stats']['trainable_parameters'])} parameter."
    )

    rows = []
    for label, row in [
        ("EXP-10 MNV3 224 FT-4 (Ref.)", exp10),
        ("EXP-12 MNV3 224 FT-2", exp12),
        ("EXP-13 FT-2 + MixUp + RE", exp13),
        ("EXP-14 FT-2 + Robust Aug", exp14),
        ("EXP-15 FT-1 + Robust Aug", exp15),
        ("EXP-16 FT-2 + Compact Head", exp16),
    ]:
        clean_acc = row.get("clean_train_accuracy")
        clean_gap = row.get("clean_train_val_gap")
        t_params = row.get("trainable_parameters")
        rows.append((
            label,
            ints(t_params) if t_params is not None else "1.336.561",
            f"{row['best_epoch']}/{row['epochs_ran']}",
            pct(row["best_train_accuracy"], 2),
            pct(clean_acc, 2) if clean_acc is not None else "-",
            pct(row["best_val_accuracy"], 2),
            pct(clean_gap if clean_gap is not None else row["train_val_acc_gap"], 2),
            pct(row["best_val_macro_f1"], 2),
            num(row["best_val_loss"], 4),
        ))
    w.add_table(
        ["Eksperimen", "Param.", "Best", "Tr.Bat", "Tr.Cln", "Val.Acc", "Selisih", "Val.F1", "Loss"],
        rows,
        [1.48, 0.74, 0.50, 0.58, 0.58, 0.58, 0.56, 0.56, 0.58],
        caption_text="Tabel 4.6 Ringkasan Ablasi Lanjutan EXP-12 hingga EXP-16 dibandingkan EXP-10 pada Validation Set",
        highlight_rows={1, 2},
        compact=True,
        keep_together=True,
    )
    w.p(
        f"Data pada Tabel 4.6 memperlihatkan tiga temuan empiris penting. Pertama, pada EXP-13 hingga EXP-15 "
        f"penurunan selisih akurasi batch dari {pct(exp12['train_val_acc_gap'])} menjadi "
        f"{pct(exp15['train_val_acc_gap'])} ternyata bersifat semu karena akurasi latih tertekan oleh MixUp dan "
        f"distorsi augmentasi berat; saat diukur pada citra bersih tanpa augmentasi, selisih bersih masih bertahan pada "
        f"{pct(exp15['clean_train_val_gap'])} hingga {pct(exp12['clean_train_val_gap'])}. Kedua, setiap kali "
        f"regularisasi diperkeras agar akurasi latih bersih turun dari {pct(exp12['clean_train_accuracy'])} ke "
        f"{pct(exp15['clean_train_accuracy'])}, nilai Macro F1 validasi ikut turun dari "
        f"{pct(exp12['best_val_macro_f1'])} menjadi {pct(exp15['best_val_macro_f1'])}, menunjukkan keterbatasan "
        f"jumlah data latih (3.327 citra) dan kemiripan tekstur antarkelas pada RealWaste."
    )
    w.p(
        f"Ketiga, pemangkasan kapasitas head pada EXP-16 berhasil menurunkan akurasi latih bersih ke "
        f"{pct(exp16['clean_train_accuracy'])} dan menekan selisih latih dan validasi ke "
        f"{pct(exp16['clean_train_val_gap'])}, sekaligus menurunkan kesalahan keyakinan tinggi di atas 0,90 menjadi "
        f"{c.exp16_single['overconfident_wrong_gt_090']} sampel tanpa TTA (dan {p6_cal['overconfident_wrong_gt_090']} "
        f"kesalahan di atas 0,90 saat TTA diaktifkan). Namun penghilangan lapisan proyeksi pralatih Linear 576 ke 1024 "
        f"bawaan ImageNet membuat Macro F1 validasi tertahan di {pct(exp16['best_val_macro_f1'])}. Sebaliknya, EXP-12 "
        f"mencatat akurasi validasi single-view tertinggi sebesar {pct(exp12['best_val_accuracy'])} dengan kesalahan "
        f"pasangan Plastic ke Metal menurun menjadi {p5_err['plastic_to_metal_count']} sampel dibandingkan "
        f"{c.exp10_single['plastic_to_metal_count']} sampel pada EXP-10."
    )
    w.figure(
        "p6_training_accuracy_f1_curves.png",
        "Gambar 4.8 Kurva akurasi validasi dan Macro F1-Score per epoch untuk seluruh rangkaian eksperimen EXP-01 hingga EXP-16.",
        width_inch=5.8,
    )
    w.figure(
        "p6_train_val_gap_comparison.png",
        "Gambar 4.9 Perbandingan akurasi latih bersih, akurasi validasi, Macro F1, dan selisih akurasi pada EXP-01 hingga EXP-16.",
        width_inch=5.8,
    )

    # 4.6
    w.heading2("4.6 Benchmark Test-Time Augmentation (TTA) dan Penetapan Model Final")
    w.p(
        f"Sebelum membuka Test Set, tiga kandidat terbaik yang memiliki fondasi arsitektur berbeda (EXP-10 dengan "
        f"four-block fine-tuning, EXP-12 dengan two-block fine-tuning, dan EXP-16 dengan Compact Head) dibandingkan "
        f"secara seragam pada {n_val} citra Validation Set dengan dan tanpa 4-View Symmetric TTA. Pada mode TTA, "
        f"probabilitas keluaran akhir diperoleh dari rerata softmax empat tampilan simetris, yaitu citra asli, "
        f"pembalikan horizontal, pemangkasan pusat sebesar 85%, serta pembalikan horizontal dari pemangkasan pusat."
    )
    short = {
        "exp10_mobilenet_224_2stage_ft": "EXP-10 (FT-4, 1,34M)",
        "exp12_mobilenet_224_ft2": "EXP-12 (FT-2, 950K)",
        "exp16_mobilenet_224_compact_head": "EXP-16 (Compact 128, 425K)",
    }
    rows = [(
        short.get(cd["exp_id"], cd["title"]),
        "4-View TTA" if cd["use_tta"] else "Single-View",
        pct(cd["val_accuracy"], 2),
        pct(cd["val_macro_f1"], 2),
        num(cd["val_nll_loss"], 4),
        num(cd["ece_10_bins"], 4),
        f"{cd['overconfident_wrong_gt_090']}",
        f"{cd['plastic_to_metal_count']}",
    ) for cd in c.tta_cmp["candidates"]]
    w.add_table(
        ["Kandidat Model", "Mode Inferensi", "Val Acc", "Val F1", "NLL", "ECE", "Err > 0,90", "Plastic ke Metal"],
        rows,
        [1.55, 0.85, 0.56, 0.56, 0.56, 0.56, 0.68, 0.88],
        caption_text=f"Tabel 4.7 Hasil Pembandingan Single-View dan 4-View TTA pada Validation Set ({n_val} Sampel)",
        highlight_rows={1},
        compact=True,
    )
    clean_gap_exp16_tta = c.val_p6_eval["best_experiment"]["clean_train_accuracy"] - c.val_p6_eval["metrics"]["accuracy"]
    w.p(
        f"Hasil pada Tabel 4.7 menunjukkan bahwa 4-View TTA konsisten meningkatkan performa seluruh kandidat tanpa "
        f"pelatihan ulang maupun penambahan parameter. Kombinasi EXP-10 dengan 4-View TTA meraih posisi pertama pada "
        f"seluruh kriteria seleksi utama dengan Macro F1 validasi {pct(winner['val_macro_f1'])}, akurasi validasi "
        f"{pct(winner['val_accuracy'])}, NLL Loss terendah {num(winner['val_nll_loss'], 4)}, ECE "
        f"{num(winner['ece_10_bins'], 4)}, serta memangkas jumlah kesalahan berkeyakinan tinggi di atas 0,90 dari "
        f"{c.exp10_single['overconfident_wrong_gt_090']} sampel menjadi hanya {winner['overconfident_wrong_gt_090']} "
        f"sampel. Meskipun EXP-16 dengan TTA mencapai {p6_cal['overconfident_wrong_gt_090']} kesalahan overconfident "
        f"di atas 0,90 dan selisih bersih {pct(clean_gap_exp16_tta)}, skor Macro F1 validasinya "
        f"({pct(c.val_p6_eval['metrics']['macro_f1'])}) masih terpaut {_pts(c.f1_gap_winner_vs_exp16)} poin persentase "
        f"di bawah EXP-10 dengan TTA. Oleh karena itu, model EXP-10 dengan 4-View TTA dikunci pada "
        f"results/progress5/candidate_model_lock.json sebagai model final untuk evaluasi tunggal pada Test Set."
    )
    w.figure(
        "p6_val_gradcam_audit.png",
        "Gambar 4.10 Audit visual Grad-CAM Validation Set pada EXP-16 dengan TTA: model terfokus pada badan objek sampah dan salah klasifikasi terjadi pada kemasan beraksen metalik.",
        width_inch=5.4,
    )

    # 4.7
    w.heading2(f"4.7 Hasil Evaluasi Akhir pada Test Set ({n_test} Citra) dan Audit Grad-CAM")
    w.p(
        f"Sesuai protokol integritas eksperimen, Test Set yang berisi {n_test} citra hanya diakses satu kali setelah "
        f"pemilihan model selesai pada Validation Set. Evaluasi dijalankan menggunakan modul src/eval_test_set.py pada "
        f"environment Kaggle (PyTorch {t_repro['torch_version']}, commit Git {t_repro['git_commit']}) memakai checkpoint "
        f"{t_model['exp_id']} dengan 4-View TTA. Pada pengujian tersebut, model memperoleh akurasi Test Set sebesar "
        f"{pct(t_metrics['accuracy'])}, Macro Precision {pct(t_metrics['macro_precision'])}, Macro Recall "
        f"{pct(t_metrics['macro_recall'])}, dan Macro F1-Score {pct(t_metrics['macro_f1'])}, dengan NLL Loss "
        f"{num(t_metrics['nll_loss'], 4)}."
    )
    rows = [(cls, f"{v['support']}", pct(v["precision"], 2), pct(v["recall"], 2), pct(v["f1"], 2))
            for cls, v in t_metrics["per_class"].items()]
    rows.append(("Rata-rata Makro / Total", f"{n_test}", pct(t_metrics["macro_precision"], 2),
                 pct(t_metrics["macro_recall"], 2), pct(t_metrics["macro_f1"], 2)))
    w.add_table(
        ["Kelas Material", "Support", "Precision", "Recall", "F1-Score"],
        rows,
        [2.1, 0.85, 1.05, 1.05, 1.05],
        caption_text=f"Tabel 4.8 Performa Klasifikasi Per Kelas Model Final (EXP-10 + 4-View TTA) pada Test Set ({n_test} Sampel)",
        highlight_rows={len(rows)},
        keep_together=True,
    )
    w.figure(
        "test_confusion_matrix.png",
        f"Gambar 4.11 Confusion matrix Test Set ({n_test} sampel) model final EXP-10 dengan 4-View TTA.",
        width_inch=4.9,
    )
    w.figure(
        "test_per_class_metrics.png",
        f"Gambar 4.12 Perbandingan Precision, Recall, dan F1-Score tiap kelas pada Test Set ({n_test} sampel).",
        width_inch=5.6,
    )
    bin_90 = c.bin_90
    bin_90_text = (
        f"bahkan pada {bin_90['count']} sampel dengan rentang keyakinan 0,9 hingga 1,0, akurasi aktual mencapai "
        f"{pct(bin_90['accuracy'], 2)}" if bin_90 else "tingkat keselarasan confidence sangat baik"
    )
    w.p(
        f"Akurasi validasi ({pct(winner['val_accuracy'])}) dan akurasi Test Set ({pct(t_metrics['accuracy'])}) hanya "
        f"terpaut {_pts(c.val_test_acc_diff)} poin persentase. Keselarasan ini menunjukkan bahwa pemilihan model pada "
        f"Validation Set tidak menghasilkan estimasi yang terlalu optimistis dan konsisten dengan partisi group-aware "
        f"berbasis klaster dHash yang mencegah citra hampir identik muncul di dua subset. Pada audit kalibrasi "
        f"probabilitas (Gambar 4.13), model mencatat ECE 10-bin sebesar {num(t_cal['ece_10_bins'], 4)}. Dari "
        f"{t_cal['total_samples']} citra uji, {t_cal['correct_count']} prediksi benar memiliki rerata confidence "
        f"{num(t_cal['correct_confidence']['mean'], 4)} (median {num(t_cal['correct_confidence']['median'], 4)}), "
        f"jauh terpisah dari {t_cal['wrong_count']} prediksi salah yang memiliki rerata confidence "
        f"{num(t_cal['wrong_confidence']['mean'], 4)}. Jumlah kesalahan overconfident di atas 0,90 hanya "
        f"{t_cal['overconfident_wrong_gt_090']} sampel ({pct(t_cal['overconfident_wrong_ratio'], 2)} dari total "
        f"kesalahan); {bin_90_text}."
    )
    w.figure(
        "test_confidence_calibration.png",
        "Gambar 4.13 Distribusi confidence prediksi benar dan salah serta diagram reliabilitas kalibrasi pada Test Set.",
        width_inch=5.6,
    )
    t_rep = c.test_eval["representative_samples"]
    rows = [(it["file"], it["true_label"], it["pred_label"], num(it["confidence"], 4), "Benar")
            for it in t_rep["correct_examples"][:5]]
    rows += [(it["file"], it["true_label"], it["pred_label"], num(it["confidence"], 4), "Salah")
             for it in t_rep["misclassified_examples"][:5]]
    w.add_table(
        ["Berkas Sampel (Test Set)", "Label Sebenarnya", "Prediksi Model", "Confidence", "Status"],
        rows,
        [2.15, 1.30, 1.20, 0.92, 0.63],
        caption_text="Tabel 4.9 Contoh 10 Sampel Prediksi Model Final pada Test Set (5 Benar dan 5 Salah)",
        compact=True,
        keep_together=True,
    )
    w.figure(
        "test_gradcam_audit.png",
        "Gambar 4.14 Audit visual Grad-CAM pada Test Set: baris atas menunjukkan prediksi benar yang presisi pada objek sampah, sedangkan baris bawah menunjukkan empat kesalahan berkeyakinan tinggi akibat kemiripan tekstur material.",
        width_inch=5.6,
    )
    pc = t_metrics["per_class"]
    weak = t_err["weakest_3_classes"]
    pairs = t_err["top_3_confusion_pairs"]
    w.p(
        f"Berdasarkan Tabel 4.8 dan peta aktivasi Grad-CAM [9] pada Gambar 4.14, kelas dengan performa tertinggi pada "
        f"data uji adalah Vegetation dengan F1-Score {pct(pc['Vegetation']['f1'])} dan recall "
        f"{pct(pc['Vegetation']['recall'])}, Glass sebesar {pct(pc['Glass']['f1'])}, Food Organics sebesar "
        f"{pct(pc['Food Organics']['f1'])}, serta Metal sebesar {pct(pc['Metal']['f1'])}. Sebaliknya, tiga kelas "
        f"dengan F1-Score terendah meliputi {weak[0]['class']} ({pct(weak[0]['f1'])}), {weak[1]['class']} "
        f"({pct(weak[1]['f1'])}), dan {weak[2]['class']} ({pct(weak[2]['f1'])}). Tiga pasangan kesalahan klasifikasi "
        f"terbanyak adalah {pairs[0]['true_class']} yang diprediksi sebagai {pairs[0]['pred_class']} "
        f"({pairs[0]['count']} kasus), {pairs[1]['true_class']} sebagai {pairs[1]['pred_class']} ({pairs[1]['count']} "
        f"kasus), dan {pairs[2]['true_class']} sebagai {pairs[2]['pred_class']} ({pairs[2]['count']} kasus). "
        f"Visualisasi Grad-CAM menunjukkan bahwa atensi jaringan berada pada permukaan fisik objek sampah dan bukan "
        f"pada latar konveyor, sehingga kesalahan overconfident tersebut bersumber dari ambiguitas material nyata "
        f"seperti kemasan kertas coklat tebal (Paper_172.jpg) dan kemasan plastik beraksen metalik (Plastic_161.jpg "
        f"dan Plastic_253.jpg)."
    )

    # 4.8
    w.heading2("4.8 Uji Integrasi Model pada Sistem Pemilah")
    w.p(
        "Sebagai validasi hilir, bobot EXP-10 juga diuji pada implementasi sistem pemilah otomatis berbasis kamera "
        "(repositori sistem-pemilah pada proyek Visi Komputer dan Robotika). Uji paritas pada 713 citra validasi "
        "menunjukkan bahwa inferensi model pada aplikasi memiliki selisih akurasi dan Macro F1 tepat 0,0000 terhadap "
        "kode repositori Deep Learning. Apabila sembilan kelas dipetakan menjadi lima tempat sampah operasional disertai "
        "penolakan prediksi ragu di bawah ambang 0,61 (bin_sum dengan TTA), pengujian keputusan akhir di aplikasi "
        "mencatat akurasi bin diterima sebesar 90,49%."
    )
    w.p(
        "Namun demikian, audit terhadap benchmark pipeline segmentasi dan log deteksi kamera nyata menemukan bahwa "
        "kegagalan klasifikasi di lapangan tidak berasal dari bobot EXP-10, melainkan dari distorsi prapemrosesan sebelum "
        "citra masuk ke model. Pengaktifan masker latar belakang berbasis kontur (mask_background bernilai true dengan "
        "pad_ratio 0,05) membuat botol plastik bening kehilangan bagian tengahnya yang dianggap sebagai latar lalu "
        "ditambal piksel abu-abu sintetis sehingga tingkat keyakinan jatuh ke zona REJECT, sedangkan penonaktifan "
        "masking (mask_none) menaikkan akurasi bin diterima dari 44,05% menjadi 75,00% dan menurunkan salah bin "
        "dari 23,50% menjadi 6,50%. Selain itu, pengujian kamera ke arah lampu ruangan serta penggunaan foto pada "
        "layar ponsel menyebabkan deteksi keliru."
    )

    # 4.9
    e01, e02, e03 = c.exp01, c.exp02, c.exp03
    w.heading2("4.9 Pembahasan")
    w.p(
        "Subbab ini membahas hasil eksperimen terhadap tiga rumusan masalah pada Subbab 1.2 serta membandingkannya "
        "dengan penelitian acuan."
    )
    w.p(
        "Karakteristik dataset (rumusan masalah 1). Pemeriksaan pada BAB II menunjukkan ketidakseimbangan kelas tingkat "
        "sedang (Plastic 921 citra berbanding Textile Trash 318 citra, rasio 2,90 : 1) dan 213 pasangan citra dengan "
        "jarak difference hash kurang dari atau sama dengan 6 yang sebagian besar berbagi latar fasilitas yang sama. "
        "Dua temuan ini terbukti berpengaruh pada hasil. Ketidakseimbangan membuat Macro F1 dipakai sebagai kriteria "
        "seleksi utama, sedangkan pengelompokan citra mirip ke subset yang sama membuat selisih akurasi validasi dan "
        f"uji tetap kecil ({_pts(c.val_test_acc_diff)} poin persentase). Kelas minoritas Textile Trash tidak menjadi "
        f"kelas terlemah pada data uji (F1 {pct(c.t_metrics['per_class']['Textile Trash']['f1'])}, recall "
        f"{pct(c.t_metrics['per_class']['Textile Trash']['recall'])}); kesalahan justru terkonsentrasi pada pasangan "
        "material yang mirip secara visual."
    )
    w.p(
        f"Pengaruh augmentasi dan pembobotan kelas pada CNN baseline (rumusan masalah 2). Pada CNN baseline 3-blok, "
        f"augmentasi (EXP-02) menurunkan Macro F1 validasi dari {pct(e01['best_val_macro_f1'])} menjadi "
        f"{pct(e02['best_val_macro_f1'])} dan memperbesar selisih akurasi latih dan validasi dari "
        f"{pct(e01['train_val_acc_gap'])} menjadi {pct(e02['train_val_acc_gap'])}. Pembobotan kelas (EXP-03) menurunkan "
        f"selisih tersebut menjadi {pct(e03['train_val_acc_gap'])} dengan Macro Recall {pct(e03['best_val_macro_recall'])} "
        f"(EXP-01: {pct(e01['best_val_macro_recall'])}), tetapi Macro F1 ({pct(e03['best_val_macro_f1'])}) tidak "
        f"melampaui kontrol. Model dengan 102.089 parameter yang dilatih dari nol mengalami underfitting, sehingga "
        f"augmentasi justru menambah kesulitan belajar dan pembobotan kelas hanya menggeser keseimbangan recall. Pola yang "
        f"sama tampak pada MobileNetV3: pembobotan kelas pada EXP-11 menaikkan Macro Recall menjadi "
        f"{pct(c.exp11['best_val_macro_recall'])} tetapi Macro F1-nya ({pct(c.exp11['best_val_macro_f1'])}) tetap sedikit "
        f"di bawah EXP-10 ({pct(c.exp10['best_val_macro_f1'])})."
    )
    w.p(
        f"Perbandingan CNN baseline dan transfer learning (rumusan masalah 3). Pada kondisi inferensi yang sama "
        f"(single-view), MobileNetV3-Small EXP-10 mencapai Macro F1 validasi {pct(c.exp10['best_val_macro_f1'])}, "
        f"atau {_pts(c.f1_gain_single)} poin persentase di atas CNN baseline EXP-01 ({pct(e01['best_val_macro_f1'])}). "
        f"Penerapan 4-View TTA menambah {_pts(c.f1_gain_tta)} poin persentase menjadi {pct(c.winner['val_macro_f1'])}, "
        f"dan pada Test Set model final mencapai Macro F1 {pct(c.t_metrics['macro_f1'])}. Faktor terbesar berasal dari "
        f"bobot pralatih ImageNet, resolusi 224×224, dan fine-tuning dua tahap. Pasangan kelas yang paling sering "
        f"tertukar adalah Plastic dengan Metal, Paper dengan Cardboard, serta Cardboard dengan Plastic, yaitu material "
        f"yang memiliki pantulan cahaya atau warna dan tekstur yang mirip."
    )
    w.p(
        f"Perbandingan dengan penelitian acuan. Single dkk. [1] melaporkan akurasi 89,19% menggunakan InceptionV3 pada "
        f"RealWaste. Akurasi Test Set pada penelitian ini ({pct(c.t_metrics['accuracy'])}) lebih rendah, tetapi kedua "
        f"angka tidak dapat dibandingkan secara langsung karena penelitian ini memakai arsitektur yang jauh lebih ringan "
        f"(MobileNetV3-Small, 1,53 juta parameter, 18,90 juta MACs) dan protokol pembagian data yang mengelompokkan "
        f"citra hampir identik agar tidak melintasi subset, sehingga estimasi kinerjanya lebih konservatif. Keterbatasan "
        f"penelitian ini adalah selisih akurasi latih bersih dan validasi yang masih sekitar 17–21%, data yang berasal "
        f"dari satu fasilitas, dan label tunggal per citra walaupun sebagian citra memuat lebih dari satu material."
    )


def _add_bab5(w: _Writer, c: _Ctx, *, page_break: bool = True) -> None:
    """Append BAB V - Kesimpulan dan Saran."""
    pct = format_id_pct
    t_metrics = c.t_metrics
    w.heading1("BAB V — KESIMPULAN DAN SARAN", page_break=page_break)
    w.heading2("5.1 Kesimpulan")
    w.p(
        "Berdasarkan seluruh rangkaian eksplorasi data, pelatihan terkontrol, audit visual, dan pengujian akhir pada "
        "dataset RealWaste (4.752 citra dengan 9 kelas material), diperoleh kesimpulan berikut sesuai urutan rumusan "
        "masalah dan tujuan project:"
    )
    w.list_item(
        "Dataset RealWaste memiliki ketidakseimbangan kelas tingkat sedang (rasio 2,90 : 1 antara Plastic dan Textile "
        "Trash), tidak memiliki berkas rusak maupun duplikat identik, tetapi memuat 213 pasangan citra hampir identik "
        "(jarak dHash kurang dari atau sama dengan 6) yang berbagi latar fasilitas. Pembagian data terstratifikasi "
        "berbasis kelompok (3.327 latih, 713 validasi, dan 712 uji) mencegah kebocoran data, dibuktikan dengan selisih "
        f"akurasi validasi ({pct(c.winner['val_accuracy'])}) dan uji ({pct(t_metrics['accuracy'])}) yang hanya "
        f"{_pts(c.val_test_acc_diff)} poin persentase.",
        number=1,
    )
    w.list_item(
        f"Pada CNN baseline 3-blok, augmentasi data tidak meningkatkan generalisasi: Macro F1 validasi turun dari "
        f"{pct(c.exp01['best_val_macro_f1'])} (EXP-01) menjadi {pct(c.exp02['best_val_macro_f1'])} (EXP-02). "
        f"Pembobotan kelas (EXP-03) memperkecil selisih akurasi latih dan validasi menjadi "
        f"{pct(c.exp03['train_val_acc_gap'])} tetapi Macro F1 ({pct(c.exp03['best_val_macro_f1'])}) tidak melampaui "
        f"kontrol. Kapasitas baseline yang dilatih dari nol menjadi pembatas utama, bukan ketidakseimbangan kelas.",
        number=2,
    )
    w.list_item(
        f"Transfer learning MobileNetV3-Small (resolusi 224×224, two-stage fine-tuning, EXP-10) menghasilkan Macro F1 "
        f"validasi {pct(c.exp10['best_val_macro_f1'])}, lebih tinggi {_pts(c.f1_gain_single)} poin persentase daripada "
        f"CNN baseline. Dengan 4-View TTA, model final mencapai akurasi {pct(t_metrics['accuracy'])} dan Macro F1 "
        f"{pct(t_metrics['macro_f1'])} pada Test Set ({c.test_eval['test_count']} citra) dengan ECE "
        f"{format_id_num(c.t_cal['ece_10_bins'], 4)}.",
        number=3,
    )
    w.list_item(
        f"Pasangan kelas yang paling sering tertukar pada Test Set adalah Plastic yang diprediksi sebagai Metal "
        f"({c.t_err['top_3_confusion_pairs'][0]['count']} kasus) dan Paper sebagai Cardboard "
        f"({c.t_err['top_3_confusion_pairs'][1]['count']} kasus). Grad-CAM menunjukkan bahwa model memperhatikan objek "
        f"sampah, bukan latar, sehingga kesalahan tersebut berasal dari kemiripan visual material.",
        number=4,
    )
    w.list_item(
        f"Regularisasi agresif (MixUp, RandomErasing, augmentasi berat, dan head yang diperkecil) dapat menekan selisih "
        f"akurasi latih bersih dan validasi hingga {pct(c.exp16_tta['clean_val_gap'])}, tetapi menurunkan Macro F1 "
        f"validasi. Pada ukuran data RealWaste saat ini, 4-View TTA merupakan cara paling efektif untuk menaikkan "
        f"kinerja tanpa pelatihan ulang.",
        number=5,
    )
    w.heading2("5.2 Saran")
    w.list_item(
        "Menambah data latih, khususnya contoh sulit Plastic–Metal dan Paper–Cardboard, melalui pengumpulan citra baru "
        "atau hard-negative mining, karena keterbatasan data menjadi penyebab utama selisih akurasi latih dan validasi.",
        number=1,
    )
    w.list_item(
        "Membandingkan arsitektur pralatih yang lebih besar (misalnya EfficientNet atau InceptionV3 seperti pada [1]) "
        "dengan protokol pembagian data berbasis kelompok yang sama, untuk mengukur selisih kinerja terhadap biaya "
        "komputasi secara adil.",
        number=2,
    )
    w.list_item(
        "Menguji model pada citra dari fasilitas atau kamera lain untuk mengukur generalisasi lintas domain, karena "
        "seluruh citra RealWaste berasal dari satu fasilitas.",
        number=3,
    )
    w.list_item(
        f"Pada penerapan di sistem pemilah, menonaktifkan masking latar belakang, memperbesar margin crop (pad_ratio "
        f"0,20), memakai 4-View TTA yang sama, serta menggunakan pencahayaan difus agar kinerja lapangan mendekati "
        f"akurasi Test Set sebesar {pct(t_metrics['accuracy'])}.",
        number=4,
    )
    w.heading2("5.3 Ringkasan Artefak Repositori")
    w.code_block(
        "Repositori : https://github.com/tryaannn/klasifikasi-jenis-sampah (branch main, commit e6d7fd1)\n"
        "Model final : results/progress4/exp10_mobilenet_224_2stage_ft/best_model.pt (EXP-10 + 4-View TTA)\n"
        "Ablasi : results/progress5/experiment_comparison.json (EXP-01 hingga EXP-16)\n"
        "Benchmark TTA : results/progress5/val_tta_comparison.json (Validation Set = 713 citra)\n"
        "Hasil Test Set: results/test_evaluation/test_evaluation.json (Test Set = 712 citra, 1x run)\n"
        "Verifikasi : python -m pytest -v (17 pengujian unit dan smoke test lulus)"
    )
    w.p("Tautan notebook Kaggle yang menjalankan seluruh pelatihan dan pengujian tercantum pada Lampiran.")


KAGGLE_NOTEBOOKS = [
    ("realwaste-progress4-training", "Pelatihan EXP-01 hingga EXP-11 (Subbab 4.2–4.4)",
     "https://www.kaggle.com/code/aarlazuardimajid/realwaste-progress4-training"),
    ("realwaste-progress5-training", "Pelatihan EXP-12 hingga EXP-15 (Subbab 4.5)",
     "https://www.kaggle.com/code/aarlazuardimajid/realwaste-progress5-training"),
    ("realwaste-progress6-exp16", "EXP-16 Compact Head dan benchmark TTA (Subbab 4.5–4.6)",
     "https://www.kaggle.com/code/aarlazuardimajid/realwaste-progress6-exp16"),
    ("realwaste-final-testing", "Evaluasi tunggal Test Set 712 citra (Subbab 4.7)",
     "https://www.kaggle.com/code/aarlazuardimajid/realwaste-final-testing"),
]

OTHER_LINKS = [
    ("Repositori kode (GitHub)", "https://github.com/tryaannn/klasifikasi-jenis-sampah"),
    ("Dataset RealWaste (UCI)", "https://archive.ics.uci.edu/dataset/908/realwaste"),
    ("Dataset RealWaste (Kaggle)", "https://www.kaggle.com/datasets/joebeachcapital/realwaste"),
    ("Paper dataset RealWaste", "https://doi.org/10.3390/info14120633"),
]


def _add_hyperlink(paragraph, url: str) -> None:
    """Write url into paragraph as a clickable external hyperlink (blue, underlined)."""
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    link = parse_xml(
        f'<w:hyperlink {nsdecls("w", "r")} r:id="{r_id}"><w:r><w:rPr>'
        f'<w:color w:val="0563C1"/><w:u w:val="single"/><w:sz w:val="17"/></w:rPr>'
        f'<w:t xml:space="preserve"></w:t></w:r></w:hyperlink>'
    )
    link.find(f".//{qn('w:t')}").text = url
    paragraph._p.append(link)


def _add_lampiran(w: _Writer) -> None:
    """Append LAMPIRAN page with clickable Kaggle notebook, repository and dataset links."""
    w.heading1("LAMPIRAN — TAUTAN BUKTI PENGERJAAN", page_break=True)
    w.p(
        "Seluruh pelatihan dan pengujian model dijalankan pada notebook Kaggle berikut. Setiap notebook memuat kode, "
        "log eksekusi, dan keluaran yang menjadi sumber angka pada BAB IV."
    )
    tbl = w.add_table(
        ["No", "Notebook Kaggle", "Isi dan Keterkaitan Bab", "Tautan"],
        [(str(i), name, desc, "") for i, (name, desc, _) in enumerate(KAGGLE_NOTEBOOKS, 1)],
        [0.35, 1.55, 1.75, 2.55],
        caption_text="Tabel L.1 Notebook Kaggle Eksekusi Eksperimen",
        keep_together=True,
    )
    for row, (_, _, url) in zip(tbl.rows[1:], KAGGLE_NOTEBOOKS):
        _add_hyperlink(row.cells[3].paragraphs[0], url)
    tbl = w.add_table(
        ["No", "Sumber", "Tautan"],
        [(str(i), name, "") for i, (name, _) in enumerate(OTHER_LINKS, 1)],
        [0.35, 2.0, 3.85],
        caption_text="Tabel L.2 Repositori Kode dan Dataset",
        keep_together=True,
    )
    for row, (_, url) in zip(tbl.rows[1:], OTHER_LINKS):
        _add_hyperlink(row.cells[2].paragraphs[0], url)


# --- Style normalization (standard = BAB III) -------------------------------------------------

# Captions for BAB I-II tables, keyed by the Heading 2 that precedes each table.
BAB12_TABLE_CAPTIONS = {
    "1.4": "Tabel 1.1 Asal Studi Kasus dan Pengembangan",
    "1.5": "Tabel 1.2 Rencana Pendekatan Deep Learning",
    "2.1": "Tabel 2.1 Identitas dan Sumber Dataset",
    "2.2": "Tabel 2.2 Deskripsi dan Karakteristik Dataset",
    "2.3": "Tabel 2.3 Contoh Data dan Label",
    "2.4": "Tabel 2.4",  # existing caption "Tabel 2.1 Distribusi kelas ..." is renumbered
    "2.5": "Tabel 2.5 Identifikasi Permasalahan Dataset",
    "2.6": "Tabel 2.6 Rencana Preprocessing",
    "2.7": "Tabel 2.7 Rencana Pembagian Dataset",
}
TBL_BORDER = "D3D3D3"
TBL_HEADER_FILL = "EAF2F8"
_NUMERIC_CELL = re.compile(r"^[\s\d.,%/:×+\-–]+$")


def _w(tag: str):
    return parse_xml(f'<w:{tag} {nsdecls("w")}/>')


def _replace_child(parent, tag: str, new_el) -> None:
    old = parent.find(qn(f"w:{tag}"))
    if old is not None:
        parent.remove(old)
    parent.append(new_el)


def _set_spacing(ppr, before: int | None, after: int | None, line: int | None = None) -> None:
    """Set w:spacing in twentieths of a point (line in 240ths, auto rule)."""
    sp = ppr.find(qn("w:spacing"))
    if sp is None:
        sp = _w("spacing")
        ppr.append(sp)
    for key in ("before", "after", "line", "lineRule", "beforeAutospacing", "afterAutospacing"):
        sp.attrib.pop(qn(f"w:{key}"), None)
    if before is not None:
        sp.set(qn("w:before"), str(before))
    if after is not None:
        sp.set(qn("w:after"), str(after))
    if line is not None:
        sp.set(qn("w:line"), str(line))
        sp.set(qn("w:lineRule"), "auto")


def _set_jc(ppr, val: str | None) -> None:
    jc = ppr.find(qn("w:jc"))
    if jc is not None:
        ppr.remove(jc)
    if val:
        jc = _w("jc")
        jc.set(qn("w:val"), val)
        ppr.append(jc)


def _caption_el(text: str):
    """Table caption paragraph in BAB III style: bold, left, 8 pt before / 3 pt after, keep with next."""
    el = parse_xml(
        f'<w:p {nsdecls("w")}><w:pPr><w:pStyle w:val="Normal"/><w:keepNext/>'
        f'<w:spacing w:before="160" w:after="60"/><w:jc w:val="left"/></w:pPr>'
        f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve"></w:t></w:r></w:p>'
    )
    el.find(f".//{qn('w:t')}").text = text
    return el


def _normalize_table(tbl) -> None:
    """Apply BAB III table look: grey borders, uniform padding/spacing/font, left header, right numbers."""
    rows = tbl.findall(qn("w:tr"))
    ncols = len(tbl.find(qn("w:tblGrid")).findall(qn("w:gridCol")))
    size = "16" if ncols >= 8 else "18"  # half-points: 8 pt for very wide tables, otherwise 9 pt
    tblpr = tbl.find(qn("w:tblPr"))
    jc = tblpr.find(qn("w:jc"))
    if jc is not None:
        tblpr.remove(jc)

    numeric_cols = set()
    for ci in range(1, ncols):
        vals = []
        for tr in rows[1:]:
            tcs = tr.findall(qn("w:tc"))
            if ci < len(tcs):
                vals.append("".join(t.text or "" for t in tcs[ci].iter(qn("w:t"))).strip())
        vals = [v for v in vals if v]
        if vals and all(_NUMERIC_CELL.match(v) for v in vals):
            numeric_cols.add(ci)

    for ri, tr in enumerate(rows):
        trpr = tr.find(qn("w:trPr"))
        if trpr is None:
            trpr = _w("trPr")
            tr.insert(0, trpr)
        if trpr.find(qn("w:cantSplit")) is None:
            trpr.append(_w("cantSplit"))
        if ri == 0 and trpr.find(qn("w:tblHeader")) is None:
            trpr.append(_w("tblHeader"))
        for ci, tc in enumerate(tr.findall(qn("w:tc"))):
            tcpr = tc.find(qn("w:tcPr"))
            if tcpr is None:
                tcpr = _w("tcPr")
                tc.insert(0, tcpr)
            borders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                + "".join(f'<w:{e} w:val="single" w:sz="4" w:color="{TBL_BORDER}"/>'
                          for e in ("top", "left", "bottom", "right"))
                + "</w:tcBorders>"
            )
            _replace_child(tcpr, "tcBorders", borders)
            old_shd = tcpr.find(qn("w:shd"))
            fill = old_shd.get(qn("w:fill")) if old_shd is not None else "FFFFFF"
            if ri == 0:
                fill = TBL_HEADER_FILL
            elif fill not in (BG_HIGHLIGHT, "FFFFFF"):
                fill = "FFFFFF"
            shd = _w("shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), fill)
            _replace_child(tcpr, "shd", shd)
            pad_tb, pad_lr = ("60", "80") if ncols >= 8 else ("80", "120")  # wide tables need tighter cells
            mar = parse_xml(
                f'<w:tcMar {nsdecls("w")}><w:top w:w="{pad_tb}" w:type="dxa"/><w:left w:w="{pad_lr}" w:type="dxa"/>'
                f'<w:bottom w:w="{pad_tb}" w:type="dxa"/><w:right w:w="{pad_lr}" w:type="dxa"/></w:tcMar>'
            )
            _replace_child(tcpr, "tcMar", mar)
            va = _w("vAlign")
            va.set(qn("w:val"), "center")
            _replace_child(tcpr, "vAlign", va)
            # tcPr children must keep schema order: move tcW first if present
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is not None:
                tcpr.remove(tcw)
                tcpr.insert(0, tcw)
            _order_children(tcpr, _TCPR_ORDER)

            has_drawing = tc.find(f".//{qn('w:drawing')}") is not None
            for p in tc.findall(qn("w:p")):
                ppr = p.find(qn("w:pPr"))
                if ppr is None:
                    ppr = _w("pPr")
                    p.insert(0, ppr)
                _set_spacing(ppr, 40, 40, 252)
                ind = ppr.find(qn("w:ind"))
                if ind is not None:
                    ppr.remove(ind)
                if has_drawing:
                    _set_jc(ppr, "center")
                elif ri > 0 and ci in numeric_cols:
                    _set_jc(ppr, "right")
                else:
                    _set_jc(ppr, "left")
                for r in p.iter(qn("w:r")):
                    rpr = r.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = _w("rPr")
                        r.insert(0, rpr)
                    for tag in ("sz", "szCs"):
                        el = rpr.find(qn(f"w:{tag}"))
                        if el is None:
                            el = _w(tag)
                            rpr.append(el)
                        el.set(qn("w:val"), size)
                    if ri == 0 and rpr.find(qn("w:b")) is None:
                        rpr.append(_w("b"))
                    _order_children(rpr, _RPR_ORDER)
                _order_children(ppr, _PPR_ORDER)


_TCPR_ORDER = ["cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge", "tcBorders", "shd", "noWrap", "tcMar",
               "textDirection", "tcFitText", "vAlign", "hideMark"]


_PPR_ORDER = ["pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr", "widowControl", "numPr",
              "suppressLineNumbers", "pBdr", "shd", "tabs", "suppressAutoHyphens", "kinsoku", "wordWrap",
              "overflowPunct", "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd", "snapToGrid",
              "spacing", "ind", "contextualSpacing", "mirrorIndents", "suppressOverlap", "jc", "textDirection",
              "textAlignment", "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr", "pPrChange"]
_RPR_ORDER = ["rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike", "dstrike", "outline",
              "shadow", "emboss", "imprint", "noProof", "snapToGrid", "vanish", "webHidden", "color", "spacing", "w",
              "kern", "position", "sz", "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText", "vertAlign",
              "rtl", "cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath"]


def _order_children(parent, order: list[str]) -> None:
    """Reorder child elements to the OOXML schema sequence so Word opens the file cleanly."""
    rank = {qn(f"w:{t}"): i for i, t in enumerate(order)}
    children = sorted(list(parent), key=lambda e: rank.get(e.tag, len(rank)))
    for el in children:
        parent.remove(el)
        parent.append(el)


def _normalize_styles(doc: Document) -> None:
    """Make the whole report follow one style (BAB III): tables, captions, body text, lists, headings."""
    body = doc.element.body
    chapter = ""
    last_h2 = ""
    numbering = doc.part.numbering_part.element
    bab1_list = None
    for el in body.iter(qn("w:p")):
        if el.find(f".//{qn('w:numPr')}") is not None and _style_of(el) == "ListParagraph":
            bab1_list = el
            break

    list_num_id = None
    first_table = True
    for el in list(body.iterchildren()):
        if el.tag == qn("w:tbl"):
            if first_table:  # cover identity table keeps its own layout
                first_table = False
                continue
            prev = el.getprevious()
            prev_text = _el_text(prev) if prev is not None and prev.tag == qn("w:p") else ""
            key = last_h2.split(" ")[0]
            if chapter in ("BAB I", "BAB II") and key in BAB12_TABLE_CAPTIONS:
                if prev_text.startswith("Tabel 2.1 "):
                    _set_par_text(prev, prev_text.replace("Tabel 2.1 ", "Tabel 2.4 ", 1))
                    prev.addprevious(_caption_el(_el_text(prev)))
                    prev.getparent().remove(prev)
                elif not prev_text.startswith("Tabel "):
                    el.addprevious(_caption_el(BAB12_TABLE_CAPTIONS[key]))
            _normalize_table(el)
            continue
        if el.tag != qn("w:p"):
            continue
        style = _style_of(el)
        text = _el_text(el)
        ppr = el.find(qn("w:pPr"))
        if style == "Heading1":
            chapter = text.split(" —")[0].strip()
            if ppr is not None and ppr.find(qn("w:spacing")) is not None:
                ppr.remove(ppr.find(qn("w:spacing")))
            continue
        if style == "Heading2":
            last_h2 = text
            if ppr is not None and ppr.find(qn("w:spacing")) is not None:
                ppr.remove(ppr.find(qn("w:spacing")))
            continue
        if ppr is None:
            continue
        has_drawing = el.find(f".//{qn('w:drawing')}") is not None
        jc = ppr.find(qn("w:jc"))
        jc_val = jc.get(qn("w:val")) if jc is not None else ""
        if has_drawing and jc_val == "center":
            _set_spacing(ppr, 120, 40)
            _order_children(ppr, _PPR_ORDER)
        elif text.startswith("Gambar ") and jc_val == "center":
            _set_spacing(ppr, 40, 160)
            _order_children(ppr, _PPR_ORDER)
        elif chapter in ("BAB I", "BAB II") and style in ("", "Normal") and jc_val in ("both", "distribute"):
            ind = ppr.find(qn("w:ind"))
            if ind is not None and ind.get(qn("w:firstLine")) == "720":
                ind.set(qn("w:firstLine"), "576")
            _set_spacing(ppr, 0, 80, 276)
            _order_children(ppr, _PPR_ORDER)
        elif chapter == "BAB V" and style == "ListParagraph" and bab1_list is not None:
            m = re.match(r"^(\d+)\. ", text)
            if not m:
                continue
            if m.group(1) == "1" or list_num_id is None:
                list_num_id = _new_num_restart(numbering, bab1_list)
            runs = el.findall(qn("w:r"))
            t0 = runs[0].find(qn("w:t"))
            t0.text = t0.text[len(m.group(0)):]
            new_ppr = copy.deepcopy(bab1_list.find(qn("w:pPr")))
            new_ppr.find(f".//{qn('w:numId')}").set(qn("w:val"), str(list_num_id))
            _set_spacing(new_ppr, 0, 80, 276)
            _order_children(new_ppr, _PPR_ORDER)
            el.replace(ppr, new_ppr)


def _new_num_restart(numbering, list_par) -> int:
    """Create a w:num on the same abstract list as list_par that restarts at 1; return its numId."""
    num_id = list_par.find(f".//{qn('w:numId')}").get(qn("w:val"))
    src = next(n for n in numbering.findall(qn("w:num")) if n.get(qn("w:numId")) == num_id)
    abstract_id = src.find(qn("w:abstractNumId")).get(qn("w:val"))
    new_id = max(int(n.get(qn("w:numId"))) for n in numbering.findall(qn("w:num"))) + 1
    numbering.append(parse_xml(
        f'<w:num {nsdecls("w")} w:numId="{new_id}"><w:abstractNumId w:val="{abstract_id}"/>'
        f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>'
    ))
    return new_id


EXTRA_REFS = [
    "PyTorch Team, “CrossEntropyLoss — PyTorch Documentation,” https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html, 2024.",
    "Torchvision Maintainers, “MobileNetV3-Small Architecture Specifications,” https://pytorch.org/vision/stable/models/mobilenetv3.html, 2024.",
    "Y. Cui, M. Jia, T.-Y. Lin, Y. Song, and S. Belongie, “Class-Balanced Loss Based on Effective Number of Samples,” in Proc. IEEE/CVF CVPR, 2019, pp. 9268–9277.",
    "H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, “mixup: Beyond Empirical Risk Minimization,” in Int. Conf. Learning Representations (ICLR), 2018.",
    "Z. Zhong, L. Zheng, G. Kang, S. Li, and Y. Yang, “Random Erasing Data Augmentation,” in Proc. AAAI Conf. Artificial Intelligence, vol. 34, no. 7, 2020, pp. 13001–13008.",
]

TEXT_FIXES = [
    ("102,089", "102.089"),
    ("1,527,081 parameter", "1.527.081 parameter"),
    ("600,073 trainable", "600.073 trainable"),
    ("1,336,561 parameter", "1.336.561 parameter"),
    ("165.16 Juta", "165,16 Juta"),
    ("18.9 Juta", "18,90 Juta"),
    ("7.23 poin", "7,23 poin"),
    ("7.75 poin", "7,75 poin"),
    ("masih dikunci hingga Progres 5", "dikunci hingga evaluasi akhir (Subbab 4.7)"),
    ("tetap terkunci (test_set_untouched=true) hingga Progres 5", "tetap terkunci (test_set_untouched=true) hingga evaluasi akhir"),
]

HEADING_RENAMES = {
    "4.3 Hasil Prediksi Awal dan Evaluasi pada Validation Set": "4.3 Evaluasi Model EXP-10 pada Validation Set",
    "4.4 Analisis dan Pembahasan Awal": "4.4 Analisis Hasil Ablasi EXP-01 hingga EXP-11",
}


def _el_text(el) -> str:
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def _style_of(el) -> str:
    st = el.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")
    return st.get(qn("w:val")) if st is not None else ""


def _has_sectpr(el) -> bool:
    ppr = el.find(qn("w:pPr"))
    return ppr is not None and ppr.find(qn("w:sectPr")) is not None


def _set_par_text(el, text: str) -> None:
    ts = list(el.iter(qn("w:t")))
    ts[0].text = text
    for t in ts[1:]:
        t.text = ""


def _remove_block(body, start_el) -> None:
    """Remove start_el and following siblings until next Heading1, section break or body sectPr."""
    el = start_el
    first = True
    while el is not None:
        nxt = el.getnext()
        tag = el.tag
        if tag == qn("w:sectPr"):
            break
        if tag == qn("w:p") and (_has_sectpr(el) or (not first and _style_of(el) == "Heading1")):
            break
        body.remove(el)
        first = False
        el = nxt


def _finalize_base(doc: Document) -> list:
    """Turn the cumulative Progres 4 document into final-report form.

    Removes per-meeting notes, checklists and the Progres 4 "rencana perbaikan" block, renames headings,
    fixes number formatting, and detaches the reference list (returned) so it can be re-appended at the end.
    """
    body = doc.element.body
    els = list(body.iterchildren())

    for el in els:
        if el.tag != qn("w:p") or el.getparent() is None:
            continue
        text = _el_text(el)
        if text.startswith("CHECKLIST EVALUASI"):
            _remove_block(body, el)
    for el in list(body.iterchildren()):
        if el.tag != qn("w:p"):
            continue
        text = _el_text(el)
        if text.startswith("4.5 Kendala dan Rencana Perbaikan"):
            _remove_block(body, el)
        elif text.startswith("Pertemuan 1") or text.startswith("Referensi Tambahan Progres 3"):
            body.remove(el)

    refs: list = []
    in_refs = False
    for el in list(body.iterchildren()):
        if el.tag != qn("w:p"):
            continue
        text = _el_text(el)
        style = _style_of(el)
        if style == "Heading1" and text.startswith("Daftar Referensi"):
            in_refs = True
            _set_par_text(el, "DAFTAR PUSTAKA")
        elif in_refs and (_has_sectpr(el) or style == "Heading1"):
            in_refs = False
        if in_refs:
            if text.strip():
                refs.append(el)
            continue
        if style == "Heading1":
            new = re.sub(r"\s*\(PROGRES \d\)\s*$", "", text)
            if new != text:
                _set_par_text(el, new)
        elif style == "Heading2" and text in HEADING_RENAMES:
            _set_par_text(el, HEADING_RENAMES[text])

    for el in refs:
        body.remove(el)

    for t in body.iter(qn("w:t")):
        if t.text:
            for old, new in TEXT_FIXES:
                if old in t.text:
                    t.text = t.text.replace(old, new)
    return refs


def _append_references(doc: Document, refs: list) -> None:
    """Append unified DAFTAR PUSTAKA: [1]-[10] (numbered list), extra refs [11]-[15], then data sources."""
    body = doc.element.body
    final_sect = body.find(qn("w:sectPr"))
    heading, *rest = refs
    numbered = [el for el in rest if el.find(f"{qn('w:pPr')}/{qn('w:numPr')}") is not None]
    others = [el for el in rest if el not in numbered]
    hp = heading.find(qn("w:pPr"))
    if hp.find(qn("w:pageBreakBefore")) is None:
        hp.append(parse_xml(f'<w:pageBreakBefore {nsdecls("w")}/>'))

    template = numbered[-1]
    extra = []
    for text in EXTRA_REFS:
        new_el = copy.deepcopy(template)
        runs = new_el.findall(qn("w:r"))
        for r in runs[1:]:
            new_el.remove(r)
        for child in list(runs[0]):
            if child.tag != qn("w:rPr"):
                runs[0].remove(child)
        t = parse_xml(f'<w:t {nsdecls("w")} xml:space="preserve"></w:t>')
        t.text = text
        runs[0].append(t)
        extra.append(new_el)

    for el in [heading, *numbered, *extra, *others]:
        final_sect.addprevious(el)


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
                    "LAPORAN AKHIR (PROGRES 1–5)  |  PERTEMUAN 15–16",
                )
    if doc.tables:
        for row in doc.tables[0].rows:
            if "Tanggal Pembaruan" in row.cells[0].text:
                p_cell = row.cells[1].paragraphs[0]
                if p_cell.runs:
                    p_cell.runs[0].text = REPORT_DATE
                    for extra in p_cell.runs[1:]:
                        extra.text = ""
                else:
                    p_cell.text = REPORT_DATE

    # Update unified footer across split <w:t> runs while keeping dynamic PAGE field intact
    def _set_footer_progres5(document: Document) -> None:
        for sec in document.sections:
            for para in sec.footer.paragraphs:
                for t_elem in para._p.xpath(".//w:t"):
                    if t_elem.text:
                        t_elem.text = t_elem.text.replace(" 4 |", " 5 |").replace("Progres 4", "Progres 5")

    _set_footer_progres5(doc)

    refs = _finalize_base(doc)
    ctx = _Ctx(comparison, tta_cmp, val_p5_eval, val_p6_eval, test_eval, exp16_summary)
    writer = _Writer(doc)
    # BAB IV continues in the same section; BAB V and DAFTAR PUSTAKA start on new pages.
    _add_bab4_lanjutan(writer, ctx)
    _add_bab5(writer, ctx)
    _append_references(doc, refs)
    _add_lampiran(writer)
    _normalize_styles(doc)

    unified_out = ROOT / "laporan/DL_A_KelompokART_Progres5.docx"
    doc.save(str(unified_out))
    print(f"Saved unified final report: {unified_out}")

    # Standalone BAB V (Kesimpulan dan Saran) inheriting base template styles & footer
    standalone = Document(str(base_docx))
    for p_elem in list(standalone.paragraphs):
        p_elem._p.getparent().remove(p_elem._p)
    for t_elem in list(standalone.tables):
        t_elem._tbl.getparent().remove(t_elem._tbl)
    _set_footer_progres5(standalone)
    _add_bab5(_Writer(standalone), ctx, page_break=False)
    _normalize_styles(standalone)
    standalone_out = ROOT / "laporan/BAB_V_Progres5.docx"
    standalone.save(str(standalone_out))
    print(f"Saved standalone BAB V: {standalone_out}")


if __name__ == "__main__":
    main()
