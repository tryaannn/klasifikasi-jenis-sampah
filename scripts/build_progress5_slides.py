"""Build the Progres 1-5 decks from the hand-edited Progres 4 deck.

Two outputs: the full deck (29 slides) and a compact deck
(`..._Progres5_Ringkas.pptx`, 14 slides, about 13 minutes; speaker notes carry
a time cue such as "[±1 menit]").

The Progres 4 deck (`output/DL_A_KelompokART_Presentasi_Progres4.pptx`) is opened
read-only and saved under a new name, so the user's manual edits to slides 1-18
survive. Changes:

- slide 3 (RQ): RQ3 is now answered with the blind test-set result;
- slide 4 (roadmap): rebuilt with five stations (P1-P5);
- slide 18: section label marks it as the end of Progres 4;
- the Progres 4 conclusion slide is replaced by a new Bagian 04 (Progres 5),
  a final conclusion and a suggestions slide;
- closing slide recap points at the test-set result;
- every "nn / NN" page label is renumbered.

Every metric comes from `results/progress5/*.json` and
`results/test_evaluation/test_evaluation.json`. The only exception is the
application-integration slide: those numbers exist only in BAB V section 5.4
of the Progres 5 report and are kept in `INTEGRATION` below.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image, ImageOps
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_progress4_slides as b  # noqa: E402
import patch_slides_v2 as pv  # noqa: E402

SRC = b.OUT
OUT = b.PROJECT / "output" / "DL_A_KelompokART_Presentasi_Progres5.pptx"
OUT_COMPACT = b.PROJECT / "output" / "DL_A_KelompokART_Presentasi_Progres5_Ringkas.pptx"
RES = b.RES

E, text, hline, vline, rect, tag = b.E, b.text, b.hline, b.vline, b.rect, b.tag
pct, num, thousands = b.pct, b.num, b.thousands
INK, INK_2, PAPER, PAPER_2, ORANGE, GREY, RULE, WHITE = (
    b.INK, b.INK_2, b.PAPER, b.PAPER_2, b.ORANGE, b.GREY, b.RULE, b.WHITE)
DISPLAY, DISPLAY_W, DISPLAY_L, BODY, MONO = b.DISPLAY, b.DISPLAY_W, b.DISPLAY_L, b.BODY, b.MONO
CLASSES, SHORT, W = b.CLASSES, b.SHORT, b.W
SECTION_PT, BODY_PT, SMALL_PT = pv.SECTION_PT, pv.BODY_PT, pv.SMALL_PT
frame, notes = pv.frame, pv.notes

# BAB V 5.4 (Progres 5 report) -- sistem-pemilah audit; no JSON artefact in this repo.
INTEGRATION = {
    "parity_gap": "0,0000",
    "bin_accept_acc": "90,49%",
    "reject_threshold": "0,61",
    "mask_on_acc": "44,05%",
    "mask_off_acc": "75,00%",
    "mask_on_wrong": "23,50%",
    "mask_off_wrong": "6,50%",
}

P5_DESC = {
    "exp10_mobilenet_224_2stage_ft": "Referensi P4 · buka 4 blok",
    "exp12_mobilenet_224_ft2": "Buka 2 blok saja",
    "exp13_mobilenet_224_ft2_mixup": "2 blok + MixUp + RandomErasing",
    "exp14_mobilenet_224_ft2_robust": "2 blok + augmentasi kamera kuat",
    "exp15_mobilenet_224_ft1_robust": "1 blok + augmentasi kamera kuat",
    "exp16_mobilenet_224_compact_head": "2 blok + compact head (128)",
}


# ----------------------------------------------------------------- data
def load() -> dict:
    d = b.load_data()
    rd = lambda p: json.loads((RES / p).read_text(encoding="utf-8"))  # noqa: E731
    d["exps5"] = rd("progress5/experiment_comparison.json")
    d["tta"] = rd("progress5/val_tta_comparison.json")
    d["lock"] = rd("progress5/candidate_model_lock.json")
    d["test"] = rd("test_evaluation/test_evaluation.json")
    d["by5"] = {e["exp_id"]: e for e in d["exps5"]}
    return d


def set_text(shape, new: str) -> None:
    """Replace a text box's text, keeping the first run's formatting."""
    runs = [r for p in shape.text_frame.paragraphs for r in p.runs]
    runs[0].text = new
    for r in runs[1:]:
        r.text = ""


def find_shape(slide, startswith: str):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text.startswith(startswith):
            return sh
    raise KeyError(startswith)


def short_exp(exp_id: str) -> str:
    return "EXP-" + exp_id[3:5]


# ----------------------------------------------------------------- edits to existing slides
def patch_rq(slide, d) -> None:
    t = d["test"]
    cnn = d["by5"]["exp01_cnn_control"]
    top = t["error_analysis"]["top_3_confusion_pairs"][0]
    status = find_shape(slide, "SEMENTARA")
    set_text(status, "TERJAWAB · P5")
    for r in status.text_frame.paragraphs[0].runs:
        r.font.color.rgb = PAPER
    # the outlined status box sits directly behind the label
    for sh in slide.shapes:
        if (not sh.has_text_frame or not sh.text_frame.text.strip()) and sh.left == status.left \
                and sh.top == status.top and sh.width == status.width:
            sh.fill.solid()
            sh.fill.fore_color.rgb = INK
            sh.line.fill.background()
    set_text(find_shape(slide, "Ya:"),
             f"Ya: F1 uji {pct(t['metrics']['macro_f1'])} vs CNN {pct(cnn['best_val_macro_f1'])}. "
             f"Tertukar terbanyak: {top['true_class']} → {top['pred_class']} ({top['count']} citra uji).")
    notes(slide, "RQ1 terjawab di Progres 2 lewat EDA. RQ2 terjawab di Progres 4: augmentasi dan class weighting "
                 "tidak menolong CNN kecil. RQ3 kini terjawab final di Progres 5 dengan Blind Test Set: "
                 f"MobileNetV3-Small mencapai Macro F1 {pct(t['metrics']['macro_f1'])} pada 712 citra uji.")


def roadmap(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "Peta jalan", "Lima progres, satu pipeline yang bisa diulang")
    n_p5 = len([e for e in d["exps5"] if int(e["exp_id"][3:5]) >= 12])
    stations = [
        ("P1", "Proposal", ["Topik & studi kasus", "Pemilihan RealWaste", "Rumusan masalah"]),
        ("P2", "Data & EDA", ["Distribusi & kualitas", "Audit near-duplicate", "Split bebas bocor"]),
        ("P3", "Desain model", ["CNN baseline 3 blok", "MobileNetV3-Small TL",
                                f"{d['pytest_p3'][0]}/{d['pytest_p3'][1]} tes CPU lulus"]),
        ("P4", "Pelatihan", [f"{len(d['exps'])} eksperimen ablasi", "GPU Tesla T4 (Kaggle)",
                             "Kandidat: EXP-10"]),
        ("P5", "Evaluasi akhir", [f"{n_p5} eksperimen lanjutan", "Benchmark 4-view TTA",
                                  f"Uji {d['test']['test_count']} citra, 1×"]),
    ]
    y_line = 3.15
    x0, step = 0.9, 2.35
    hline(s, 0.6, y_line, W - 1.2, color=INK, weight=2.0)
    for i, (code, name, items) in enumerate(stations):
        x = x0 + i * step
        current = i == len(stations) - 1
        col = ORANGE if current else INK
        rect(s, x - 0.17, y_line - 0.17, 0.34, 0.34, fill=col, shape=MSO_SHAPE.OVAL)
        text(s, x - 0.3, 1.75, 2.2, 1.0, code, font=DISPLAY, size=60, color=col, line=0.85)
        if current:
            text(s, x + 0.95, 2.2, 1.45, 0.3, "POSISI SEKARANG", font=MONO, size=9, color=ORANGE, bold=True,
                 spacing=1)
        text(s, x - 0.3, 3.55, 2.25, 0.45, name, font=DISPLAY_W, size=19, color=INK)
        for j, it in enumerate(items):
            text(s, x - 0.3, 4.15 + j * 0.42, 2.25, 0.4, [[("— ", {"color": GREY}), (it, {})]],
                 font=BODY, size=12.5, color=INK_2)
    rect(s, 0.6, 5.85, W - 1.2, 0.75, fill=PAPER_2)
    text(s, 0.85, 5.85, W - 1.7, 0.75,
         [[("Aturan main sejak awal:  ", {"font": MONO, "size": SMALL_PT, "color": ORANGE, "bold": True}),
           ("seed 42 · augmentasi hanya di data latih · test set dibuka satu kali setelah model dikunci · "
            "semua angka dibaca langsung dari berkas hasil eksperimen.", {})]],
         font=BODY, size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Alur kerja per progres. Sekarang kami di Progres 5: eksperimen lanjutan, pemilihan model final "
             "dengan TTA di validation set, lalu evaluasi satu kali pada test set.")
    return s


KAGGLE_BASE = "kaggle.com/code/aarlazuardimajid/"
KAGGLE_NOTEBOOKS = ["realwaste-progress4-training", "realwaste-progress5-training",
                    "realwaste-progress6-exp16", "realwaste-final-testing"]


def patch_closing(slide, d) -> None:
    set_text(find_shape(slide, str(len(d["exps"]))), str(len(d["exps5"])))
    set_text(find_shape(slide, "VAL MACRO F1"), "TEST MACRO F1")
    for sh in slide.shapes:
        if sh.has_text_frame and re.fullmatch(r"\d+,\d+%", sh.text_frame.text):
            set_text(sh, pct(d["test"]["metrics"]["macro_f1"]))
    add_kaggle_links(slide)
    notes(slide, CLOSING_NOTES)


CLOSING_NOTES = ("Rekap: 4.752 citra, nol kebocoran grup, 16 eksperimen, dan Macro F1 79,43% pada Blind Test Set. "
                 "Notebook Kaggle untuk pelatihan dan pengujian tercantum di bawah dan di Lampiran laporan. "
                 "Lalu sesi tanya jawab.")


def add_kaggle_links(slide) -> None:
    """Kaggle notebooks (same four links as the report's Lampiran); GitHub footer moves down."""
    find_shape(slide, "github.com/").top = E(6.98)
    text(slide, 0.6, 6.0, 12, 0.25, "NOTEBOOK KAGGLE  ·  " + KAGGLE_BASE, font=MONO, size=9, color=ORANGE,
         bold=True, spacing=1)
    for row in range(2):
        tb = text(slide, 0.6, 6.25 + row * 0.24, 12, 0.24, "", font=MONO, size=9.5, color=PAPER)
        p = tb.text_frame.paragraphs[0]
        for k in range(2):
            slug = KAGGLE_NOTEBOOKS[row * 2 + k]
            r = p.add_run()
            r.text = slug
            r.hyperlink.address = "https://www." + KAGGLE_BASE + slug
            b._style_run(r, MONO, 9.5, PAPER, False, False, None)
            if k == 0:
                sep = p.add_run()
                sep.text = "   ·   "
                b._style_run(sep, MONO, 9.5, GREY, False, False, None)


# ----------------------------------------------------------------- new slides (Progres 5)
def s_mitigation(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Mitigasi overfitting", "Lima eksperimen lanjutan untuk menutup celah latih–validasi")
    ids = list(P5_DESC)
    rows = [d["by5"][i] for i in ids]
    cols = [("EKSPERIMEN", 1.25, PP_ALIGN.LEFT), ("PERUBAHAN", 3.35, PP_ALIGN.LEFT),
            ("PARAM LATIH", 1.35, PP_ALIGN.RIGHT), ("LATIH BATCH", 1.25, PP_ALIGN.RIGHT),
            ("LATIH BERSIH", 1.3, PP_ALIGN.RIGHT), ("VAL ACC", 1.1, PP_ALIGN.RIGHT),
            ("GAP BERSIH", 1.25, PP_ALIGN.RIGHT), ("VAL F1", 1.28, PP_ALIGN.RIGHT)]
    x0, y0, rh = 0.6, 1.6, 0.46
    xs = [x0]
    for _, w, _ in cols:
        xs.append(xs[-1] + w)
    for (name, w, al), x in zip(cols, xs):
        text(s, x, y0, w - 0.08, 0.3, name, font=MONO, size=SMALL_PT, color=GREY, bold=True, spacing=1, align=al)
    hline(s, x0, y0 + 0.34, xs[-1] - x0, color=INK, weight=1.0)
    gaps = {e["exp_id"]: (e["clean_train_val_gap"] if e["clean_train_val_gap"] is not None
                          else e["train_val_acc_gap"]) for e in rows}
    min_gap = min(gaps, key=gaps.get)
    for i, e in enumerate(rows):
        y = y0 + 0.42 + i * rh
        ref = i == 0
        if ref:
            rect(s, x0, y, xs[-1] - x0, rh, fill=PAPER_2)
        vals = [
            (short_exp(e["exp_id"]), {"font": DISPLAY_W, "size": 15}),
            (P5_DESC[e["exp_id"]], {"font": BODY, "size": 13}),
            (thousands(e["trainable_parameters"]), {}),
            (pct(e["best_train_accuracy"]), {}),
            (pct(e["clean_train_accuracy"]) if e["clean_train_accuracy"] is not None else "—", {}),
            (pct(e["best_val_accuracy"]), {}),
            (pct(gaps[e["exp_id"]]) + ("*" if e["clean_train_val_gap"] is None else ""),
             {"color": ORANGE, "bold": True} if e["exp_id"] == min_gap else {}),
            (pct(e["best_val_macro_f1"]), {"bold": True}),
        ]
        for k, ((txt, ov), (_, w, al)) in enumerate(zip(vals, cols)):
            text(s, xs[k], y, w - 0.08, rh, txt, font=ov.get("font", MONO), size=ov.get("size", 13),
                 color=ov.get("color", INK if k != 1 else INK_2), bold=ov.get("bold", False), align=al,
                 anchor=MSO_ANCHOR.MIDDLE)
        hline(s, x0, y + rh, xs[-1] - x0, color=RULE, weight=0.5)
    text(s, x0, y0 + 0.47 + len(rows) * rh, 11.5, 0.25,
         "* EXP-10 belum mengukur akurasi latih bersih; nilai = celah batch.   Semua angka: validation set, 713 citra.",
         font=MONO, size=9, color=GREY)

    e12, e15, e16 = (d["by5"][k] for k in ("exp12_mobilenet_224_ft2", "exp15_mobilenet_224_ft1_robust",
                                            "exp16_mobilenet_224_compact_head"))
    p5 = rows[1:]
    clean = [e["clean_train_val_gap"] for e in p5 if e["exp_id"] != e16["exp_id"]]
    findings = [
        ("Celah batch turun semu",
         f"{pct(e12['train_val_acc_gap'])} → {pct(e15['train_val_acc_gap'])} karena MixUp dan augmentasi menekan "
         f"akurasi latih. Diukur bersih, celah tetap {pct(min(clean))}–{pct(max(clean))}."),
        ("Regularisasi naik, F1 turun",
         f"Latih bersih {pct(e12['clean_train_accuracy'])} → {pct(e15['clean_train_accuracy'])}, Val F1 ikut "
         f"turun {pct(e12['best_val_macro_f1'])} → {pct(e15['best_val_macro_f1'])}. Data latih terbatas."),
        ("Head kecil, celah terkecil",
         f"EXP-16: {thousands(e16['trainable_parameters'])} param latih, gap {pct(e16['clean_train_val_gap'])} "
         f"— tapi Val F1 hanya {pct(e16['best_val_macro_f1'])}."),
    ]
    fw = (W - 1.2 - 2 * 0.25) / 3
    for i, (h, body) in enumerate(findings):
        x, y = 0.6 + i * (fw + 0.25), 5.15
        rect(s, x, y, fw, 1.65, fill=INK)
        text(s, x + 0.2, y + 0.12, 0.6, 0.45, f"0{i + 1}", font=DISPLAY, size=24, color=ORANGE)
        text(s, x + 0.75, y + 0.17, fw - 0.9, 0.4, h, font=DISPLAY_W, size=16, color=PAPER)
        text(s, x + 0.2, y + 0.62, fw - 0.4, 1.0, body, font=BODY, size=12, color=RULE, line=1.15)
    notes(s, "Progres 5 menindaklanjuti celah 19,40% EXP-10. Kami membuka lebih sedikit blok backbone, menambah "
             "MixUp, RandomErasing, augmentasi kamera, dan memperkecil head. Kami juga mengukur akurasi latih "
             "bersih, tanpa augmentasi, supaya celahnya adil. Hasilnya: celah batch terlihat turun, tapi celah "
             "bersih tetap sekitar 17 sampai 21 persen, dan setiap regularisasi tambahan menurunkan Macro F1.")
    return s


def s_tradeoff(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Trade-off", "Celah mengecil, performa ikut turun")
    ids = [k for k in P5_DESC if k != "exp10_mobilenet_224_2stage_ft"]
    exps = [d["by5"][k] for k in ids]
    cd = CategoryChartData()
    cd.categories = [short_exp(e["exp_id"]) for e in exps]
    cd.add_series("Val Macro F1", [e["best_val_macro_f1"] for e in exps])
    cd.add_series("Gap latih bersih − val", [e["clean_train_val_gap"] for e in exps])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(0.45), E(1.55), E(8.0), E(5.0), cd)
    ch = gf.chart
    b.style_chart_text(ch, 12)
    ch.has_title = False
    ch.has_legend = True
    ch.legend.include_in_layout = False
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.font.name = MONO
    ch.legend.font.size = Pt(11)
    va = ch.value_axis
    va.minimum_scale = 0
    va.maximum_scale = 1.0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = PAPER_2
    va.tick_labels.number_format = '0%'
    va.tick_labels.number_format_is_linked = False
    va.format.line.fill.background()
    ch.category_axis.format.line.color.rgb = INK
    ch.category_axis.tick_labels.font.size = Pt(12)
    plot = ch.plots[0]
    plot.gap_width = 60
    plot.overlap = 0
    for si, col in enumerate((INK_2, ORANGE)):
        ser = plot.series[si]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
        for i, e in enumerate(exps):
            v = e["best_val_macro_f1"] if si == 0 else e["clean_train_val_gap"]
            dl = ser.points[i].data_label
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
            dl.text_frame.text = pct(v, 1)
            for r in dl.text_frame.paragraphs[0].runs:
                r.font.name = MONO
                r.font.size = Pt(10.5)
                r.font.color.rgb = INK_2 if si == 0 else ORANGE
                r.font.bold = si == 1
    text(s, 0.6, 6.6, 8, 0.3, "Validation set, 713 citra. Gap = akurasi latih bersih (tanpa augmentasi) − akurasi validasi.",
         font=MONO, size=9, color=GREY)

    e10 = d["by5"]["exp10_mobilenet_224_2stage_ft"]
    e16 = d["by5"]["exp16_mobilenet_224_compact_head"]
    x0 = 9.0
    text(s, x0, 1.65, 3.75, 0.3, "EKSTREM DUA SISI", font=MONO, size=SMALL_PT, color=GREY, bold=True, spacing=1)
    for i, (e, lab) in enumerate(((e10, "kapasitas terbesar"), (e16, "kapasitas terkecil"))):
        y = 2.05 + i * 1.55
        hline(s, x0, y, 3.75, color=INK, weight=1.0)
        text(s, x0, y + 0.1, 2.3, 0.8, pct(e["best_val_macro_f1"]), font=DISPLAY, size=42,
             color=ORANGE if i == 0 else INK, line=0.9)
        text(s, x0 + 2.3, y + 0.15, 1.45, 0.8,
             [short_exp(e["exp_id"]), thousands(e["trainable_parameters"]), "param latih"],
             font=MONO, size=10, color=INK_2, line=1.1, align=PP_ALIGN.RIGHT)
        text(s, x0, y + 0.95, 3.75, 0.3, f"Val Macro F1 · {lab}", font=MONO, size=10, color=GREY)
    rect(s, x0, 5.25, 3.75, 1.5, fill=INK)
    text(s, x0 + 0.2, 5.3, 3.35, 1.4,
         [[("Kesimpulan →  ", {"bold": True, "color": ORANGE, "font": MONO, "size": SMALL_PT}),
           ("dengan 3.327 citra latih, memangkas kapasitas tidak memberi model yang lebih baik. "
            "Kandidat terbaik tetap model berkapasitas besar.", {})]],
         font=BODY, size=13, color=PAPER, line=1.15, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Grafik ini memperlihatkan trade-off. Dari EXP-12 ke EXP-16 celah bersih mengecil, tapi Macro F1 "
             "validasi juga turun. EXP-16 dengan compact head punya celah terkecil, tetapi F1-nya 74,93%, jauh "
             "di bawah EXP-10. Jadi kapasitas tidak kami pangkas; kami mencari peningkatan lewat cara lain, yaitu TTA.")
    return s


def tta_tiles(imgs, rel: str) -> list[str]:
    img = Image.open(b.RAW / rel).convert("RGB")
    s = min(img.size)
    l, t = (img.width - s) // 2, (img.height - s) // 2
    base = img.crop((l, t, l + s, t + s))
    c = int(s * 0.85)
    o = (s - c) // 2
    crop = base.crop((o, o, o + c, o + c))
    views = [base, ImageOps.mirror(base), crop, ImageOps.mirror(crop)]
    out = []
    for v in views:
        imgs.n += 1
        p = imgs.dir / f"tta_{imgs.n:03d}.jpg"
        v.resize((480, 480), Image.LANCZOS).save(p, quality=86)
        out.append(str(p))
    return out


def s_tta(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Test-Time Augmentation", "Empat sudut pandang, satu keputusan — model final dikunci")
    # 4-view diagram
    tile, gap = 1.62, 0.1
    labels = ["ASLI", "FLIP-H", "CROP 85%", "FLIP + CROP"]
    for i, p in enumerate(tta_tiles(imgs, d["samples"]["Plastic"][0])):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * (tile + gap), 1.65 + r * (tile + gap)
        s.shapes.add_picture(p, E(x), E(y), E(tile), E(tile))
        rect(s, x, y + tile - 0.3, tile, 0.3, fill=INK)
        text(s, x, y + tile - 0.3, tile, 0.3, labels[i], font=MONO, size=9.5, color=PAPER, bold=True,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1)
    text(s, 0.6, 5.12, 3.35, 1.6,
         [[("Rerata softmax ", {"bold": True, "color": INK}),
           ("dari empat tampilan simetris. Tanpa pelatihan ulang, tanpa parameter tambahan.", {})]],
         font=BODY, size=13, color=INK_2, line=1.2)

    cands = d["tta"]["candidates"]
    order = ["exp10_mobilenet_224_2stage_ft", "exp12_mobilenet_224_ft2", "exp16_mobilenet_224_compact_head"]
    rows = sorted(cands, key=lambda c: (order.index(c["exp_id"]), not c["use_tta"]))
    win = d["tta"]["validation_winner"]
    cols = [("MODEL", 1.3, PP_ALIGN.LEFT), ("MODE", 1.1, PP_ALIGN.LEFT), ("VAL ACC", 1.0, PP_ALIGN.RIGHT),
            ("VAL F1", 1.0, PP_ALIGN.RIGHT), ("NLL", 0.85, PP_ALIGN.RIGHT), ("ECE", 0.85, PP_ALIGN.RIGHT),
            ("ERR>0,9", 0.85, PP_ALIGN.RIGHT), ("PLS→MTL", 0.95, PP_ALIGN.RIGHT)]
    x0, y0, rh = 4.35, 1.6, 0.47
    xs = [x0]
    for _, w, _ in cols:
        xs.append(xs[-1] + w)
    for (name, w, al), x in zip(cols, xs):
        text(s, x, y0, w - 0.06, 0.3, name, font=MONO, size=SMALL_PT - 0.5, color=GREY, bold=True, align=al)
    hline(s, x0, y0 + 0.34, xs[-1] - x0, color=INK, weight=1.0)
    for i, c in enumerate(rows):
        y = y0 + 0.42 + i * rh + (0.1 if i >= 2 else 0) + (0.1 if i >= 4 else 0)
        is_win = c["exp_id"] == win["exp_id"] and c["use_tta"] == win["use_tta"]
        if is_win:
            rect(s, x0 - 0.06, y, xs[-1] - x0 + 0.12, rh, fill=ORANGE)
        fg = WHITE if is_win else INK
        vals = [short_exp(c["exp_id"]), "4-view TTA" if c["use_tta"] else "single-view",
                pct(c["val_accuracy"]), pct(c["val_macro_f1"]), num(c["val_nll_loss"]), num(c["ece_10_bins"]),
                str(c["overconfident_wrong_gt_090"]), str(c["plastic_to_metal_count"])]
        for k, (v, (_, w, al)) in enumerate(zip(vals, cols)):
            text(s, xs[k], y, w - 0.06, rh, v, font=DISPLAY_W if k == 0 else (BODY if k == 1 else MONO),
                 size=14 if k == 0 else 12.5, color=fg, bold=(k == 3), align=al, anchor=MSO_ANCHOR.MIDDLE)
        if not is_win:
            hline(s, x0, y + rh, xs[-1] - x0, color=RULE, weight=0.5)

    lock = d["lock"]["final_champion"]
    rect(s, x0, 5.3, xs[-1] - x0, 1.45, fill=INK)
    text(s, x0 + 0.25, 5.35, xs[-1] - x0 - 0.5, 1.35,
         [[("DIKUNCI  ", {"font": MONO, "size": SMALL_PT, "color": ORANGE, "bold": True}),
           (f"{lock['experiment_id']} + {lock['tta_views']}-view TTA — Macro F1 val {pct(lock['val_macro_f1'])}, "
            f"NLL {num(lock['val_nll_loss'])}, kesalahan yakin > 0,90 turun 15 → {lock['overconfident_wrong_gt_090']}.", {})],
          [("Kriteria: F1 validasi tertinggi, lalu NLL terendah. Test set belum disentuh saat penguncian.",
            {"color": GREY, "size": 12})]],
         font=BODY, size=13.5, color=PAPER, line=1.15, after=4, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "TTA: setiap citra diprediksi dari empat tampilan, yaitu asli, dibalik horizontal, dipotong tengah 85%, "
             "dan kombinasi keduanya, lalu softmax-nya dirata-rata. Tiga kandidat diuji dengan dan tanpa TTA di "
             "validation set. TTA menaikkan semua model. EXP-10 dengan TTA menang: Macro F1 80,06% dan NLL terendah, "
             "lalu dikunci di candidate_model_lock.json sebelum test set dibuka.")
    return s


def s_test(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Blind Test Set", "Hasil akhir: test set dibuka satu kali")
    t = d["test"]
    m = t["metrics"]
    val_acc = d["lock"]["final_champion"]["val_accuracy"]
    text(s, 0.55, 1.55, 6, 2.2, pct(m["macro_f1"]), font=DISPLAY, size=120, color=ORANGE, line=0.8)
    text(s, 0.65, 3.45, 5.8, 0.3, f"TEST MACRO F1  ·  {t['test_count']} CITRA  ·  EXP-10 + TTA", font=MONO,
         size=11, color=INK, bold=True, spacing=2)
    small = [(pct(m["accuracy"]), "Akurasi uji"), (pct(m["macro_precision"]), "Macro precision"),
             (pct(m["macro_recall"]), "Macro recall"),
             (f"{num(abs(val_acc - m['accuracy']) * 100, 2)} poin", "selisih akurasi val–uji")]
    for i, (val, lab) in enumerate(small):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * 2.85, 4.05 + r * 1.3
        hline(s, x, y, 2.6, color=INK, weight=1.0)
        text(s, x, y + 0.08, 2.6, 0.6, val, font=DISPLAY, size=30, color=ORANGE if i == 3 else INK, line=0.9)
        text(s, x, y + 0.7, 2.6, 0.3, lab.upper(), font=MONO, size=10, color=GREY, spacing=1)

    pc = sorted(m["per_class"].items(), key=lambda kv: -kv[1]["f1"])
    x0, y0, bw = 6.85, 1.6, 4.15
    text(s, x0, y0, 5.9, 0.3, "F1 PER KELAS · UJI", font=MONO, size=SMALL_PT, color=GREY, bold=True, spacing=2)
    text(s, x0 + 5.0, y0, 0.9, 0.3, "RECALL", font=MONO, size=10, color=GREY, bold=True, spacing=1,
         align=PP_ALIGN.RIGHT)
    for i, (cls, vals) in enumerate(pc):
        y = y0 + 0.42 + i * 0.53
        code, col = CLASSES[cls]
        tag(s, x0, y + 0.07, code, col, w=0.48, h=0.24, size=8)
        rect(s, x0 + 0.6, y + 0.06, bw, 0.26, fill=PAPER_2)
        rect(s, x0 + 0.6, y + 0.06, bw * vals["f1"], 0.26, fill=col)
        text(s, x0 + 0.68, y + 0.06, 2.5, 0.26, SHORT.get(cls, cls), font=BODY, size=9.5, color=WHITE,
             bold=True, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x0 + 0.6 + bw + 0.08, y + 0.04, 0.8, 0.3, pct(vals["f1"], 1), font=MONO, size=10,
             color=INK, bold=True)
        text(s, x0 + 5.0, y + 0.06, 0.9, 0.3, pct(vals["recall"], 1), font=MONO, size=9, color=GREY,
             align=PP_ALIGN.RIGHT)
    notes(s, f"Test set 712 citra dibuka satu kali dengan model yang sudah dikunci. Macro F1 {pct(m['macro_f1'])}, "
             f"akurasi {pct(m['accuracy'])}. Akurasi validasi {pct(val_acc)} hanya berbeda "
             f"{num(abs(val_acc - m['accuracy']) * 100, 2)} poin, bukti split group-aware mencegah kebocoran. "
             "Vegetation, Glass, dan Food Organics paling kuat; Cardboard, Plastic, dan Misc Trash paling lemah.")
    return s


def s_test_errors(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Analisis kesalahan uji", "Pola kesalahan sama dengan validasi: plastik mengilap, kertas tebal")
    t = d["test"]
    cm = t["metrics"]["confusion_matrix"]
    names = list(t["metrics"]["per_class"].keys())
    top = t["error_analysis"]["top_3_confusion_pairs"]
    top_cells = {(names.index(x["true_class"]), names.index(x["pred_class"])) for x in top}
    n, cell = len(names), 0.5
    gx, gy = 1.25, 2.0
    text(s, gx, 1.42, n * cell, 0.25, "PREDIKSI →", font=MONO, size=10, color=GREY, bold=True, spacing=1)
    tb = text(s, 0.15, gy + n * cell / 2 - 0.15, 1.2, 0.3, "AKTUAL →", font=MONO, size=10, color=GREY,
              bold=True, spacing=1, align=PP_ALIGN.CENTER)
    tb.rotation = -90
    for j in range(n):
        code, col = CLASSES[names[j]]
        text(s, gx + j * cell, gy - 0.28, cell, 0.25, code, font=MONO, size=7.5, color=col, bold=True,
             align=PP_ALIGN.CENTER)
    for i in range(n):
        code, col = CLASSES[names[i]]
        text(s, gx - 0.55, gy + i * cell, 0.5, cell, code, font=MONO, size=7.5, color=col, bold=True,
             align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        rs = sum(cm[i])
        for j in range(n):
            val = cm[i][j]
            frac = val / rs if rs else 0
            x, y = gx + j * cell, gy + i * cell
            if i == j:
                tt = 0.25 + 0.75 * frac
                base = (0x15, 0x15, 0x15)
                bg = tuple(int(PAPER[k] + (base[k] - PAPER[k]) * tt) for k in range(3))
                fg = PAPER if tt > 0.5 else INK
            elif (i, j) in top_cells:
                bg, fg = tuple(ORANGE), WHITE
            elif val:
                tt = min(0.15 + frac * 2.5, 0.6)
                bg = tuple(int(PAPER[k] + (RULE[k] - PAPER[k]) * (tt / 0.6)) for k in range(3))
                fg = INK_2
            else:
                bg, fg = tuple(PAPER), RULE
            rect(s, x + 0.015, y + 0.015, cell - 0.03, cell - 0.03, fill=RGBColor(*bg))
            if val:
                text(s, x, y, cell, cell, str(val), font=MONO, size=9, color=fg,
                     bold=(i == j or (i, j) in top_cells), align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, gx - 0.55, gy + n * cell + 0.12, n * cell + 0.55, 0.3,
         f"Confusion matrix EXP-10 + TTA · test set · {t['test_count']} citra", font=MONO, size=10, color=GREY)

    x0 = 6.4
    for k, x in enumerate(top):
        y = 1.65 + k * 0.82
        hline(s, x0, y, 3.0, color=INK, weight=1.0)
        text(s, x0, y + 0.08, 0.8, 0.6, str(x["count"]), font=DISPLAY, size=34, color=ORANGE, line=0.9)
        ca, cb = CLASSES[x["true_class"]], CLASSES[x["pred_class"]]
        tag(s, x0 + 0.95, y + 0.24, ca[0], ca[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 1.5, y + 0.21, 0.35, 0.3, "→", font=BODY, size=13, color=INK, align=PP_ALIGN.CENTER)
        tag(s, x0 + 1.9, y + 0.24, cb[0], cb[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 0.95, y + 0.5, 2.1, 0.25, f"{SHORT.get(x['true_class'], x['true_class'])} → "
                                               f"{SHORT.get(x['pred_class'], x['pred_class'])}",
             font=MONO, size=10, color=GREY)
    cal = t["calibration"]
    top_bin = cal["reliability_bins"][-1]
    rect(s, x0, 4.2, 3.0, 2.55, fill=INK)
    text(s, x0 + 0.2, 4.28, 2.6, 2.4,
         [[(str(cal["overconfident_wrong_gt_090"]), {"font": DISPLAY, "size": 40, "color": ORANGE})],
          [(f"dari {cal['wrong_count']} kesalahan punya confidence > 0,90.", {})],
          [(f"Pada {top_bin['count']} prediksi ≥ 0,9, akurasi {pct(top_bin['accuracy'])}. "
            f"ECE {num(cal['ece_10_bins'])}.", {"color": GREY, "size": 11})]],
         font=BODY, size=12.5, color=PAPER, line=1.15, after=4)

    wrong = t["representative_samples"]["misclassified_examples"][0]
    px, ptile = 9.7, 3.05
    s.shapes.add_picture(imgs.square(wrong["file"]), E(px), E(1.65), E(ptile), E(ptile))
    tc = CLASSES[wrong["true_label"]]
    text(s, px, 1.65 + ptile + 0.1, ptile, 0.25, Path(wrong["file"]).name, font=MONO, size=9, color=GREY)
    rows = [("LABEL", wrong["true_label"], tc[1]), ("PREDIKSI", wrong["pred_label"], ORANGE),
            ("CONFIDENCE", num(wrong["confidence"], 4), INK)]
    for i, (k, val, col) in enumerate(rows):
        y = 5.15 + i * 0.5
        hline(s, px, y, ptile, color=RULE)
        text(s, px, y + 0.12, 1.3, 0.3, k, font=MONO, size=9, color=GREY, spacing=1)
        text(s, px + 1.3, y + 0.08, ptile - 1.3, 0.3, val, font=DISPLAY_W, size=14, color=col, align=PP_ALIGN.RIGHT)
    notes(s, "Kesalahan terbanyak di test set: Plastic jadi Metal 23 citra, Paper jadi Cardboard 17, Cardboard jadi "
             "Plastic 10 — pola yang sama dengan validasi. Kalibrasi baik: hanya 4 dari 151 kesalahan yang yakin di "
             "atas 0,90, dan prediksi dengan confidence di atas 0,9 benar 98,62%. Contoh kanan: kemasan kertas tebal "
             "dikira kardus.")
    return s


def s_gradcam(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Grad-CAM", "Model melihat objek, bukan latar konveyor")
    src = b.ROOT / "figures" / "test_gradcam_audit.png"
    fx, fy, fw, fh = 0.6, 1.6, 8.75, 3.75
    rect(s, fx, fy, fw, fh, fill=WHITE, line=RULE)
    with Image.open(src) as im:
        ar = im.width / im.height
    pw = fw - 0.2
    ph = pw / ar
    if ph > fh - 0.2:
        ph = fh - 0.2
        pw = ph * ar
    s.shapes.add_picture(imgs.fit(src, 2400), E(fx + (fw - pw) / 2), E(fy + (fh - ph) / 2), E(pw), E(ph))
    text(s, fx, fy + fh + 0.08, fw, 0.25, "Atas: prediksi benar  ·  Bawah: kesalahan dengan confidence tinggi  ·  test set",
         font=MONO, size=9, color=GREY)

    pts = [
        ("Fokus pada objek", "Area panas jatuh di badan sampah, bukan latar konveyor atau bayangan."),
        ("Salah karena material", "Kesalahan yakin berasal dari ambiguitas nyata: kertas cokelat tebal, plastik beraksen metalik."),
        ("Bukan kebocoran latar", "Dengan split group-aware, model tidak bisa menghafal latar foto yang sama."),
    ]
    x0 = 9.65
    for i, (h, body) in enumerate(pts):
        y = 1.6 + i * 1.25
        hline(s, x0, y, 3.08, color=INK, weight=1.0)
        text(s, x0, y + 0.1, 3.08, 0.35, h, font=DISPLAY_W, size=16, color=ORANGE if i == 1 else INK)
        text(s, x0, y + 0.47, 3.08, 0.8, body, font=BODY, size=12, color=INK_2, line=1.15)

    errs = d["test"]["representative_samples"]["misclassified_examples"][:4]
    cw = (W - 1.2 - 3 * 0.15) / 4
    for i, e in enumerate(errs):
        x, y = 0.6 + i * (cw + 0.15), 5.8
        rect(s, x, y, cw, 0.95, fill=PAPER_2)
        ca, cb = CLASSES[e["true_label"]], CLASSES[e["pred_label"]]
        tag(s, x + 0.15, y + 0.14, ca[0], ca[1], w=0.5, h=0.24, size=8)
        text(s, x + 0.68, y + 0.11, 0.3, 0.3, "→", font=BODY, size=12, color=INK, align=PP_ALIGN.CENTER)
        tag(s, x + 1.0, y + 0.14, cb[0], cb[1], w=0.5, h=0.24, size=8)
        text(s, x + cw - 1.1, y + 0.1, 0.95, 0.35, num(e["confidence"], 2), font=DISPLAY_W, size=16,
             color=ORANGE, align=PP_ALIGN.RIGHT)
        text(s, x + 0.15, y + 0.55, cw - 0.3, 0.3, Path(e["file"]).name, font=MONO, size=10, color=INK_2)
    notes(s, "Audit Grad-CAM pada test set. Baris atas prediksi benar, baris bawah kesalahan yang yakin. Dalam kedua "
             "kasus perhatian model ada di objek sampah, bukan di latar. Kesalahan muncul pada benda yang memang "
             "ambigu secara material, misalnya kemasan plastik dengan aksen logam.")
    return s


def s_integration(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Integrasi aplikasi", "Dari notebook ke sistem pemilah berbasis kamera")
    I = INTEGRATION
    stats = [
        (I["parity_gap"], "selisih paritas", "Akurasi & Macro F1 aplikasi vs repo Deep Learning, 713 citra validasi."),
        (I["bin_accept_acc"], "akurasi bin diterima",
         f"9 kelas → 5 tempat sampah, prediksi ragu < {I['reject_threshold']} ditolak (TTA)."),
        (f"{I['mask_on_acc']} → {I['mask_off_acc']}", "akurasi bin, masking dimatikan",
         f"Salah bin turun {I['mask_on_wrong']} → {I['mask_off_wrong']} pada benchmark kamera."),
    ]
    for i, (big, lab, sub) in enumerate(stats):
        x = 0.6 + i * 4.1
        hline(s, x, 1.65, 3.85, color=INK, weight=1.0)
        text(s, x, 1.78, 3.85, 0.9, big, font=DISPLAY, size=44 if i < 2 else 36,
             color=ORANGE if i == 2 else INK, line=0.9)
        text(s, x, 2.72, 3.85, 0.3, lab.upper(), font=MONO, size=SMALL_PT, color=INK, bold=True, spacing=1)
        text(s, x, 3.05, 3.75, 0.7, sub, font=BODY, size=12, color=INK_2, line=1.15)

    cols = [
        ("MASALAH DI LAPANGAN", GREY, [
            "Masker latar berbasis kontur memotong botol plastik bening, lalu menambalnya dengan abu-abu → REJECT.",
            "Kamera mengarah ke lampu dan foto di layar ponsel memicu deteksi keliru.",
        ]),
        ("PERBAIKAN KONFIGURASI", ORANGE, [
            "mask_background = false, pad_ratio 0,05 → 0,20.",
            "4-view TTA simetris disamakan dengan repo; uji benda fisik di atas meja polos.",
        ]),
    ]
    for i, (h, col, items) in enumerate(cols):
        x = 0.6 + i * 6.25
        y = 4.15
        rect(s, x, y, 5.9, 2.6, fill=INK if i else PAPER_2)
        text(s, x + 0.25, y + 0.18, 5.4, 0.3, h, font=MONO, size=SMALL_PT, color=col, bold=True, spacing=2)
        for j, it in enumerate(items):
            text(s, x + 0.25, y + 0.62 + j * 0.95, 5.4, 0.9, [[("› ", {"color": ORANGE}), (it, {})]],
                 font=BODY, size=13, color=PAPER if i else INK, line=1.15)
    notes(s, "Validasi hilir: bobot EXP-10 dipasang di aplikasi sistem pemilah (proyek Visi Komputer dan Robotika). "
             "Inferensinya identik dengan repo ini, selisih 0,0000. Kegagalan di lapangan ternyata bukan dari model, "
             "melainkan dari prapemrosesan: masking latar merusak objek bening. Mematikan masking menaikkan akurasi "
             "bin dari 44,05% ke 75,00%. Sumber angka: laporan Progres 5, BAB V subbab 5.4.")
    return s


SUGGESTION_BAR = ("tambah data & hard-negative Plastic/Metal, Paper/Cardboard  ·  bandingkan EfficientNet / "
                  "InceptionV3  ·  uji lintas fasilitas & kamera  ·  aplikasi: mask off, pad_ratio 0,20, 4-view TTA")


def conclusion_items(d) -> list[tuple[str, str, str, str]]:
    """(big number, label, heading, body) per point; same numbers and framing as BAB V 5.1."""
    t = d["test"]
    m = t["metrics"]
    lock = d["lock"]["final_champion"]
    cnn = d["by5"]["exp01_cnn_control"]
    e10 = d["by5"]["exp10_mobilenet_224_2stage_ft"]
    e16_tta = next(c for c in d["tta"]["candidates"]
                   if c["exp_id"] == "exp16_mobilenet_224_compact_head" and c["use_tta"])
    top = t["error_analysis"]["top_3_confusion_pairs"]
    # Same framing as BAB V 5.1: EXP-10 vs CNN without TTA, then the TTA gain on top.
    gain = (e10["best_val_macro_f1"] - cnn["best_val_macro_f1"]) * 100
    tta_gain = (lock["val_macro_f1"] - e10["best_val_macro_f1"]) * 100
    gap = abs(lock["val_accuracy"] - m["accuracy"]) * 100
    best_cls = max(m["per_class"].items(), key=lambda kv: kv[1]["f1"])
    return [
        (pct(m["macro_f1"]), "F1 uji",
         "Transfer learning unggul",
         f"MobileNetV3-Small 224 px, two-stage FT: +{num(gain, 2)} poin F1 val di atas CNN kontrol; "
         f"TTA +{num(tta_gain, 2)} poin. Akurasi uji {pct(m['accuracy'])}."),
        (f"{num(gap, 2)} poin", "selisih val–uji",
         "Split bebas bocor terbukti",
         f"Split stratified + group-aware (dHash) membuat akurasi val {pct(lock['val_accuracy'])} dan uji "
         f"{pct(m['accuracy'])} nyaris sama."),
        (pct(e16_tta["clean_val_gap"]), "gap EXP-16 + TTA",
         "Regularisasi ada batasnya",
         f"MixUp, augmentasi berat, dan head kecil menekan celah hingga {pct(e16_tta['clean_val_gap'])}, tapi F1 "
         f"ikut turun. TTA lebih efektif (ECE uji {num(t['calibration']['ece_10_bins'])})."),
        (str(top[0]["count"]), f"{SHORT.get(top[0]['true_class'], top[0]['true_class'])} → "
                               f"{SHORT.get(top[0]['pred_class'], top[0]['pred_class'])}",
         "Grad-CAM: fokus pada objek",
         f"Terkuat {best_cls[0]} (F1 {pct(best_cls[1]['f1'])}). Kesalahan tersisa dari kemiripan material "
         f"Plastic–Metal dan Paper–Cardboard ({top[1]['count']})."),
        (INTEGRATION["parity_gap"], "selisih paritas",
         "Siap dipakai di aplikasi",
         "Inferensi CPU identik dengan repo, asalkan masking latar tidak merusak objek bening."),
    ]


def conclusion_notes(with_suggestions: bool) -> str:
    return (("[±1,5 menit] " if with_suggestions else "") + "Lima kesimpulan. Satu, transfer learning jauh mengungguli CNN dari nol, dengan Macro F1 uji 79,43%. "
             "Dua, split bebas bocor terbukti karena akurasi validasi dan uji hanya selisih 0,17 poin. Tiga, "
             "regularisasi agresif mengecilkan celah tapi menurunkan performa; TTA lebih efektif. Empat, Grad-CAM "
             "menunjukkan model melihat objek; kesalahan tersisa karena kemiripan material. Lima, model siap dipakai "
             "di aplikasi pemilah." + (" Saran: menambah data sulit Plastic–Metal dan Paper–Cardboard, membandingkan "
                                       "arsitektur pralatih yang lebih besar, menguji di fasilitas dan kamera lain, "
                                       "serta menyamakan konfigurasi aplikasi."
                                       if with_suggestions else ""))


def s_conclusion(prs, d, with_suggestions: bool = False):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "Kesimpulan", "Lima jawaban dari Progres 1 sampai 5")
    items = conclusion_items(d)
    y0, rh = (1.55, 0.87) if with_suggestions else (1.6, 1.04)
    big_pt = 28 if with_suggestions else 32
    for i, (big, lab, head, body) in enumerate(items):
        y = y0 + i * rh
        hline(s, 0.6, y, W - 1.2, color=INK if i == 0 else RULE, weight=1.0)
        text(s, 0.6, y + 0.12, 0.6, 0.55, f"0{i + 1}", font=DISPLAY, size=24 if with_suggestions else 26,
             color=ORANGE)
        text(s, 1.3, y + 0.08, 2.6, 0.55, big, font=DISPLAY, size=big_pt, color=ORANGE if i == 0 else INK, line=0.9)
        text(s, 1.32, y + rh - 0.33, 2.6, 0.3, lab.upper(), font=MONO, size=10, color=GREY, spacing=1)
        text(s, 4.1, y + 0.15, 3.4, 0.7, head, font=DISPLAY_W, size=17 if with_suggestions else 18, color=INK,
             line=1.0)
        text(s, 7.55, y + 0.1, 5.18, rh - 0.1, body, font=BODY, size=12 if with_suggestions else 13, color=INK_2,
             line=1.1)
    if with_suggestions:
        rect(s, 0.6, 6.0, W - 1.2, 0.82, fill=INK)
        text(s, 0.85, 6.0, W - 1.7, 0.82,
             [[("SARAN →  ", {"font": MONO, "size": SMALL_PT, "color": ORANGE, "bold": True}),
               (SUGGESTION_BAR, {})]],
             font=BODY, size=12.5, color=PAPER, line=1.1, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, conclusion_notes(with_suggestions))
    return s


def s_suggestions(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "Saran", "Empat langkah pengembangan berikutnya")
    # Same four points, same order, as BAB V 5.2 of the report.
    rows = [
        ("Tambah data kelas yang mirip",
         "Data latih terbatas; Plastic–Metal dan Paper–Cardboard masih sumber kesalahan utama.",
         "Kumpulkan citra baru atau hard-negative mining untuk pasangan tersebut."),
        ("Bandingkan arsitektur lebih besar",
         "Kinerja vs biaya komputasi belum diukur di luar MobileNetV3-Small.",
         "EfficientNet / InceptionV3 dengan split group-aware yang sama."),
        ("Uji lintas domain",
         "Seluruh citra RealWaste berasal dari satu fasilitas.",
         "Uji pada citra dari fasilitas dan kamera lain."),
        ("Samakan konfigurasi aplikasi",
         "Masking latar merusak objek bening; crop terlalu sempit.",
         "mask_background = false, pad_ratio 0,20, 4-view TTA, cahaya difus."),
    ]
    heads = [("ARAH", 0.6, 3.6), ("ALASAN", 4.45, 3.9), ("LANGKAH", 8.75, 4.0)]
    for h, x, w in heads:
        text(s, x, 1.7, w, 0.3, h, font=MONO, size=SMALL_PT, color=ORANGE if h == "LANGKAH" else GREY,
             bold=True, spacing=2)
    for i, (k, why, how) in enumerate(rows):
        y = 2.05 + i * 1.18
        hline(s, 0.6, y, W - 1.2, color=INK, weight=1.0)
        text(s, 0.6, y + 0.12, 0.6, 0.6, f"0{i + 1}", font=DISPLAY, size=26, color=ORANGE)
        text(s, 1.25, y + 0.16, 2.95, 0.95, k, font=DISPLAY_W, size=17, color=INK, line=1.0)
        text(s, 4.45, y + 0.18, 3.8, 0.95, why, font=BODY, size=13, color=INK_2, line=1.15)
        text(s, 8.4, y + 0.12, 0.3, 0.4, "→", font=BODY, size=18, color=ORANGE)
        text(s, 8.75, y + 0.18, 4.0, 0.95, how, font=BODY, size=14, color=INK, bold=True, line=1.15)
    notes(s, "Saran, sama dengan BAB V 5.2 laporan: satu, menambah data sulit Plastic–Metal dan Paper–Cardboard "
             "atau hard-negative mining; dua, membandingkan arsitektur pralatih yang lebih besar seperti EfficientNet "
             "dengan split yang sama; tiga, menguji di fasilitas dan kamera lain; empat, menyamakan konfigurasi "
             "aplikasi dengan pipeline evaluasi.")
    return s


# ----------------------------------------------------------------- compact-deck slides
def s_models_compact(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P3 · Arsitektur", "Dua kandidat: belajar dari nol vs meminjam pengetahuan ImageNet")
    m = d["verify"]["models"]
    cols = [
        ("A", "CNN Baseline", m["cnn_baseline"],
         ["Conv–ReLU–MaxPool × 3 (32 / 64 / 128)", "Head: Linear 128→64 → Dropout 0,3 → 9 kelas",
          "Dilatih dari nol · Adam lr 1e-3"]),
        ("B", "MobileNetV3-Small", m["mobilenet_v3_small"],
         ["Backbone pretrained ImageNet-1K", "Head: Linear 576→1024 · Hardswish → 9 kelas",
          "Backbone beku, lalu fine-tune blok akhir"]),
    ]
    for i, (letter, name, mm, specs) in enumerate(cols):
        x = 0.6 + i * 6.25
        text(s, x, 1.65, 0.6, 0.7, letter, font=DISPLAY, size=40, color=ORANGE)
        text(s, x + 0.65, 1.78, 5.0, 0.5, name, font=DISPLAY_W, size=24, color=INK)
        hline(s, x, 2.45, 5.85, color=INK, weight=1.0)
        text(s, x, 2.6, 5.85, 0.9, thousands(mm["total_parameters"]), font=DISPLAY, size=54, color=INK, line=0.9)
        sub = ("parameter, semua dilatih" if mm["trainable_parameters"] == mm["total_parameters"]
               else f"parameter · {thousands(mm['trainable_parameters'])} dilatih saat backbone beku")
        text(s, x, 3.55, 5.85, 0.35, sub.upper(), font=MONO, size=SMALL_PT, color=GREY, spacing=1)
        for j, sp in enumerate(specs):
            text(s, x, 4.1 + j * 0.5, 5.85, 0.45, [[("› ", {"color": ORANGE}), (sp, {})]],
                 font=BODY, size=BODY_PT + 1, color=INK_2)
    vline(s, 6.67, 1.7, 3.95, color=RULE)
    rect(s, 0.6, 5.95, W - 1.2, 0.8, fill=PAPER_2)
    p3 = d["pytest_p3"]
    text(s, 0.85, 5.95, W - 1.7, 0.8,
         [[("KONTRAK SAMA  ", {"font": MONO, "size": SMALL_PT, "color": ORANGE, "bold": True}),
           (f"input [B, 3, H, W] → logits [B, 9]  ·  CrossEntropyLoss  ·  seed {d['verify']['seed']}  ·  "
            f"{p3[0]}/{p3[1]} pytest lulus sebelum pelatihan", {})]],
         font=BODY, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "[±50 detik] Model A: CNN kecil dari nol, sekitar 102 ribu parameter, sebagai pembanding. Model B: "
             "MobileNetV3-Small pretrained ImageNet, 1,5 juta parameter; awalnya backbone dibekukan lalu blok "
             "akhirnya di-fine-tune. Kontrak input-output sama sehingga perbandingannya adil.")
    return s


def s_errors_gradcam(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "P5 · Kesalahan & Grad-CAM", "Model melihat objek; salahnya karena material yang mirip")
    t = d["test"]
    top = t["error_analysis"]["top_3_confusion_pairs"]
    x0 = 0.6
    text(s, x0, 1.6, 3.6, 0.3, "KESALAHAN TERBANYAK · UJI", font=MONO, size=SMALL_PT, color=GREY, bold=True,
         spacing=1)
    for k, x in enumerate(top):
        y = 1.98 + k * 0.78
        hline(s, x0, y, 3.6, color=INK, weight=1.0)
        text(s, x0, y + 0.08, 0.8, 0.6, str(x["count"]), font=DISPLAY, size=32, color=ORANGE, line=0.9)
        ca, cb = CLASSES[x["true_class"]], CLASSES[x["pred_class"]]
        tag(s, x0 + 0.95, y + 0.14, ca[0], ca[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 1.5, y + 0.11, 0.35, 0.3, "→", font=BODY, size=13, color=INK, align=PP_ALIGN.CENTER)
        tag(s, x0 + 1.9, y + 0.14, cb[0], cb[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 0.95, y + 0.42, 2.65, 0.25, f"{SHORT.get(x['true_class'], x['true_class'])} → "
                                                f"{SHORT.get(x['pred_class'], x['pred_class'])}",
             font=MONO, size=10, color=GREY)
    cal = t["calibration"]
    top_bin = cal["reliability_bins"][-1]
    rect(s, x0, 4.45, 3.6, 2.3, fill=INK)
    text(s, x0 + 0.2, 4.52, 3.2, 2.15,
         [[(str(cal["overconfident_wrong_gt_090"]), {"font": DISPLAY, "size": 38, "color": ORANGE})],
          [(f"dari {cal['wrong_count']} kesalahan punya confidence > 0,90.", {})],
          [(f"Prediksi ≥ 0,9 ({top_bin['count']} citra) benar {pct(top_bin['accuracy'])}. "
            f"ECE {num(cal['ece_10_bins'])}.", {"color": GREY, "size": 11.5})]],
         font=BODY, size=13, color=PAPER, line=1.15, after=4)

    src = b.ROOT / "figures" / "test_gradcam_audit.png"
    fx, fy, fw = 4.5, 1.6, W - 0.6 - 4.5
    with Image.open(src) as im:
        ar = im.width / im.height
    pw = fw - 0.2
    ph = pw / ar
    fh = ph + 0.2
    rect(s, fx, fy, fw, fh, fill=WHITE, line=RULE)
    s.shapes.add_picture(imgs.fit(src, 2400), E(fx + 0.1), E(fy + 0.1), E(pw), E(ph))
    text(s, fx, fy + fh + 0.06, fw, 0.25, "Grad-CAM test set  ·  atas: benar  ·  bawah: salah dengan confidence tinggi",
         font=MONO, size=9, color=GREY)
    pts = [
        ("Fokus pada objek", "Area panas di badan sampah, bukan latar konveyor."),
        ("Ambiguitas nyata", "Kertas cokelat tebal, plastik beraksen metalik."),
        ("Pola konsisten", "Pasangan yang tertukar sama dengan di validasi."),
    ]
    pw3 = (fw - 2 * 0.2) / 3
    for i, (h, body) in enumerate(pts):
        x, y = fx + i * (pw3 + 0.2), 5.45
        hline(s, x, y, pw3, color=INK, weight=1.0)
        text(s, x, y + 0.08, pw3, 0.35, h, font=DISPLAY_W, size=15, color=ORANGE if i == 1 else INK)
        text(s, x, y + 0.45, pw3, 0.85, body, font=BODY, size=12, color=INK_2, line=1.15)
    notes(s, "[±1 menit] Kesalahan terbanyak di test set: Plastic jadi Metal 23, Paper jadi Cardboard 17, Cardboard "
             "jadi Plastic 10. Hanya 4 dari 151 kesalahan yang yakin di atas 0,90. Grad-CAM menunjukkan model "
             "melihat badan objek, bukan latar; kesalahannya datang dari material yang memang mirip.")
    return s


# ----------------------------------------------------------------- deck assembly
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def open_source():
    prs = Presentation(str(SRC))
    for sl in prs.slides:
        if sl.has_notes_slide and sl.notes_slide.notes_placeholder is not None:
            pv._NOTES_TEMPLATE = sl.notes_slide.notes_placeholder._element
            break
    orig = list(prs.slides._sldIdLst)
    assert len(orig) == 20, len(orig)
    sl = list(prs.slides)
    assert "PETA JALAN" in find_shape(sl[3], "PETA").text_frame.text
    assert find_shape(sl[18], "KESIMPULAN")
    assert find_shape(sl[19], "PENUTUP")
    return prs, orig, sl


def common_edits(sl, d, n_slides_hint: str) -> None:
    notes(sl[0], "Perkenalan kelompok ART. Topik: klasifikasi 9 jenis material sampah dari foto dunia nyata "
                 "(dataset RealWaste). Presentasi mencakup Progres 1 sampai 5: dari masalah, data, desain model, "
                 f"16 eksperimen pelatihan, hingga evaluasi akhir pada test set.{n_slides_hint}")
    patch_rq(sl[2], d)
    patch_closing(sl[19], d)


def new_els(prs, n: int) -> list:
    return list(prs.slides._sldIdLst)[-n:]


def finalize(prs, orig, seq, out: Path) -> int:
    lst = prs.slides._sldIdLst
    keep = {id(e) for e in seq}
    for el in orig:
        if id(el) not in keep:
            prs.part.drop_rel(el.get(RID))
    for el in list(lst):
        lst.remove(el)
    for el in seq:
        lst.append(el)
    total = len(prs.slides)
    pat = re.compile(r"^\d{2} / \d{2}$")
    for i, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            if sh.has_text_frame and pat.match(sh.text_frame.text):
                set_text(sh, f"{i:02d} / {total:02d}")
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out))
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {total} slides)")
    return total


def prepend_notes(slide, prefix: str) -> None:
    old = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
    notes(slide, f"{prefix} {old}".strip())


def build_full(d, imgs) -> None:
    prs, orig, sl = open_source()
    common_edits(sl, d, "")
    set_text(find_shape(sl[17], "KENDALA"), "AKHIR P4 · KENDALA & LANGKAH BERIKUTNYA")
    roadmap(prs, d)
    road_el = new_els(prs, 1)[0]
    env = d["test"]["reproducibility"]
    dv = b.divider(prs, 0, "04", "EVALUASI", "Progres 5",
                   f"{len(d['exps5']) - len(d['exps'])} eksperimen lanjutan, benchmark TTA di validation set, "
                   f"lalu Blind Test Set {d['test']['test_count']} citra dibuka satu kali "
                   f"(PyTorch {env['torch_version']}, commit {env['git_commit']}).")
    for sh in dv.shapes:  # match the user's edited dividers: label and detail at 14 pt
        if sh.has_text_frame and (sh.text_frame.text.startswith("BAGIAN") or sh.text_frame.text[:1].isdigit()
                                  and "eksperimen" in sh.text_frame.text):
            for r in (r for p in sh.text_frame.paragraphs for r in p.runs):
                r.font.size = Pt(SECTION_PT)
    notes(dv, "Bagian keempat: Progres 5, evaluasi lanjutan dan pengujian akhir.")
    new = [dv, s_mitigation(prs, d), s_tradeoff(prs, d), s_tta(prs, d, imgs), s_test(prs, d),
           s_test_errors(prs, d, imgs), s_gradcam(prs, d, imgs), s_integration(prs, d),
           s_conclusion(prs, d), s_suggestions(prs, d)]
    p5_els = new_els(prs, len(new))
    seq = orig[:3] + [road_el] + orig[4:18] + p5_els + [orig[19]]
    finalize(prs, orig, seq, OUT)


def build_compact(d, imgs) -> None:
    """14 slides, about 1 minute each (presentation limit: 15 minutes)."""
    prs, orig, sl = open_source()
    common_edits(sl, d, "")
    timing = {0: "[±20 detik]", 1: "[±50 detik]", 2: "[±1 menit]", 5: "[±50 detik]", 13: "[±1 menit]",
              19: "[±20 detik]"}
    for i, t in timing.items():
        prepend_notes(sl[i], t)
    prepend_notes(sl[7], "[±1 menit] Catatan audit P2: tidak ada berkas rusak, tetapi ditemukan citra hampir "
                         "identik (dHash), sebagian beda label — karena itu split dibuat per grup kemiripan.")
    models = s_models_compact(prs, d)
    p5 = [s_mitigation(prs, d), s_tta(prs, d, imgs), s_test(prs, d), s_errors_gradcam(prs, d, imgs),
          s_integration(prs, d), s_conclusion(prs, d, with_suggestions=True)]
    els = new_els(prs, 1 + len(p5))
    m_el, (mit, tta, test, errg, integ, concl) = els[0], els[1:]
    for slide, t in zip(p5[:5], ["[±1,5 menit] Konteks: di akhir P4, EXP-10 masih punya celah latih–validasi "
                                 "19,40%.", "[±1 menit]", "[±1,5 menit]", "", "[±50 detik]"]):
        if t:
            prepend_notes(slide, t)
    seq = [orig[0], orig[1], orig[2], orig[5], orig[7], m_el, orig[13],
           mit, tta, test, errg, integ, concl, orig[19]]
    assert finalize(prs, orig, seq, OUT_COMPACT) == 14


def main() -> None:
    d = load()
    imgs = b.ImageCache()
    build_full(d, imgs)
    # The compact deck has manual font edits; rebuilding it would drop them.
    # Text updates go through patch_progress5_ringkas.py instead.
    if "--rebuild-compact" in sys.argv or not OUT_COMPACT.exists():
        build_compact(d, imgs)
    else:
        print(f"Skipped {OUT_COMPACT.name} (manual edits); run patch_progress5_ringkas.py, "
              "or pass --rebuild-compact to rebuild it.")


if __name__ == "__main__":
    main()
