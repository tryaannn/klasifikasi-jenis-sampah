"""Patch the hand-edited Progres 4 deck in place (v2).

- Replace the single architecture slide with two slides (Model A / Model B)
  so the architecture diagrams are large enough to read.
- Add a "Kesimpulan" slide before the closing slide.
- Renumber the "nn / NN" page labels (text only; formatting kept).

Every other slide is left untouched, so manual font/layout edits survive.
Typography of new slides follows the user's edits: section label 14 pt,
body text 14 pt, small mono labels 10.5 pt.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_progress4_slides as b  # noqa: E402

DECK = b.OUT
E, text, hline, rect = b.E, b.text, b.hline, b.rect
_NOTES_TEMPLATE = None


def notes(slide, txt: str) -> None:
    """Write speaker notes; the edited deck's notes master lacks a body placeholder,
    so copy one from an existing notes page when needed."""
    import copy
    ns = slide.notes_slide
    if ns.notes_text_frame is None and _NOTES_TEMPLATE is not None:
        ns.shapes._spTree.append(copy.deepcopy(_NOTES_TEMPLATE))
    if ns.notes_text_frame is not None:
        ns.notes_text_frame.text = txt
INK, INK_2, PAPER, PAPER_2, ORANGE, GREY, RULE, WHITE = (
    b.INK, b.INK_2, b.PAPER, b.PAPER_2, b.ORANGE, b.GREY, b.RULE, b.WHITE)
DISPLAY, DISPLAY_W, BODY, MONO = b.DISPLAY, b.DISPLAY_W, b.BODY, b.MONO
W = b.W

SECTION_PT, BODY_PT, SMALL_PT = 14, 14, 10.5


def frame(slide, section: str, title: str):
    b.set_bg(slide, PAPER)
    text(slide, 0.6, 0.42, 8, 0.25, section.upper(), font=MONO, size=SECTION_PT, color=ORANGE, bold=True, spacing=2)
    text(slide, 0.6, 0.68, 11.6, 0.8, title, font=DISPLAY, size=32, color=INK, line=0.95)
    hline(slide, 0.6, 7.0, W - 1.2, color=RULE)
    text(slide, 0.6, 7.07, 8, 0.22, "KELOMPOK ART  ·  KLASIFIKASI SAMPAH REALWASTE  ·  DEEP LEARNING A",
         font=MONO, size=8, color=GREY, spacing=1)
    text(slide, W - 2.6, 7.07, 2.0, 0.22, "00 / 00", font=MONO, size=8, color=GREY,
         align=PP_ALIGN.RIGHT, spacing=1)


def model_slide(prs, d, imgs, letter, part, name, title, mm, fig, specs, footer_items):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, f"P3 · Arsitektur ({part}/2)", title)

    # left column
    text(s, 0.6, 1.6, 0.6, 0.7, letter, font=DISPLAY, size=40, color=ORANGE)
    text(s, 1.25, 1.72, 3.9, 0.5, name, font=DISPLAY_W, size=22, color=INK)
    hline(s, 0.6, 2.4, 4.55, color=INK, weight=1.0)
    text(s, 0.6, 2.55, 4.5, 0.8, b.thousands(mm["total_parameters"]), font=DISPLAY, size=48, color=INK, line=0.9)
    sub = ("parameter, semua dilatih" if mm["trainable_parameters"] == mm["total_parameters"]
           else f"parameter · {b.thousands(mm['trainable_parameters'])} dilatih saat backbone beku")
    text(s, 0.6, 3.38, 4.5, 0.5, sub, font=MONO, size=SMALL_PT, color=GREY, line=1.1)
    for j, sp in enumerate(specs):
        text(s, 0.6, 3.95 + j * 0.45, 4.55, 0.42, [[("› ", {"color": ORANGE}), (sp, {})]],
             font=BODY, size=BODY_PT, color=INK_2)
    rect(s, 0.6, 5.9, 4.55, 0.85, fill=PAPER_2)
    text(s, 0.8, 5.9, 4.2, 0.85, [[(footer_items[0] + "  ", {"font": MONO, "size": SMALL_PT, "color": ORANGE, "bold": True}),
                                   (footer_items[1], {})]],
         font=BODY, size=12, color=INK, anchor=MSO_ANCHOR.MIDDLE, line=1.1)

    # big figure
    fx, fy, fw, fh = 5.5, 1.6, 7.23, 5.15
    rect(s, fx, fy, fw, fh, fill=WHITE, line=RULE)
    src = b.ROOT / "figures" / fig
    with Image.open(src) as im:
        ar = im.width / im.height
    ph = fh - 0.2
    pw = ph * ar
    if pw > fw - 0.2:
        pw = fw - 0.2
        ph = pw / ar
    s.shapes.add_picture(imgs.fit(src, 2000), E(fx + (fw - pw) / 2), E(fy + (fh - ph) / 2), E(pw), E(ph))
    return s


def conclusion_slide(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, "Kesimpulan", "Apa yang sudah kami ketahui sampai Progres 4")
    ex = {e["exp_id"]: e for e in d["exps"]}
    best = ex[d["val"]["best_experiment"]["exp_id"]]
    cnn = [e for e in d["exps"] if e["model_name"] == "cnn_baseline"]
    cnn_best = max(cnn, key=lambda e: e["best_val_macro_f1"])
    top = d["val"]["error_analysis"]["top_3_confusion_pairs"][0]
    split = d["split"]["metadata"]
    gain = (best["best_val_macro_f1"] - cnn_best["best_val_macro_f1"]) * 100
    items = [
        (f"{split['integrity']['group_overlaps']}", "grup bocor",
         "Data siap dan bersih",
         f"RealWaste tidak seimbang ({b.num(d['summary']['kelas'][0]['rasio_terhadap_min'], 2)} : 1) dan memuat "
         f"citra kembar. Split stratified + group-aware menjamin tidak ada kebocoran."),
        (b.pct(cnn_best["best_val_macro_f1"]), "F1 CNN terbaik",
         "CNN dari nol tidak cukup",
         f"Semua varian CNN baseline underfit. Augmentasi ({b.pct(ex['exp02_cnn_aug']['best_val_macro_f1'])}) dan "
         f"class weighting ({b.pct(ex['exp03_cnn_weighted']['best_val_macro_f1'])}) tidak menolong."),
        (b.pct(best["best_val_macro_f1"]), "F1 EXP-10",
         "Transfer learning unggul",
         f"MobileNetV3-Small + 224 px + two-stage fine-tuning: +{b.num(gain, 2)} poin di atas CNN terbaik, "
         f"kalibrasi baik (ECE {b.num(d['val']['calibration']['ece_10_bins'], 4)})."),
        (b.pct(best["train_val_acc_gap"]), "celah latih–val",
         "Belum selesai",
         f"Masih overfit dan {top['true_class']} sering terbaca {top['pred_class']} ({top['count']} citra). "
         f"Semua angka dari validation set; test set tetap dikunci."),
    ]
    cw, ch = 5.9, 2.45
    for i, (big, lab, head, body) in enumerate(items):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * (cw + 0.33), 1.65 + r * (ch + 0.15)
        hline(s, x, y, cw, color=INK, weight=1.0)
        text(s, x, y + 0.15, 0.6, 0.6, f"0{i + 1}", font=DISPLAY, size=28, color=ORANGE)
        text(s, x + 0.7, y + 0.12, 1.9, 0.75, big, font=DISPLAY, size=40, color=INK if i != 2 else ORANGE, line=0.9)
        text(s, x + 0.72, y + 0.85, 1.9, 0.3, lab.upper(), font=MONO, size=SMALL_PT, color=GREY, spacing=1)
        text(s, x + 2.65, y + 0.18, cw - 2.65, 0.45, head, font=DISPLAY_W, size=18, color=INK)
        text(s, x + 2.65, y + 0.66, cw - 2.65, 1.75, body, font=BODY, size=BODY_PT - 1, color=INK_2, line=1.15)
    notes(s, "Kesimpulan sampai Progres 4: data sudah bersih dan bebas bocor; CNN dari nol tidak cukup; "
             "transfer learning MobileNetV3-Small dengan resolusi 224 dan two-stage fine-tuning memberi 79,16% "
             "Macro F1 di validation set. Pekerjaan yang tersisa: menekan overfitting, kelas Plastic vs Metal, "
             "dan evaluasi akhir pada test set.")
    return s


def main() -> None:
    d = b.load_data()
    imgs = b.ImageCache()
    prs = Presentation(str(DECK))
    global _NOTES_TEMPLATE
    for sl in prs.slides:
        if sl.has_notes_slide and sl.notes_slide.notes_placeholder is not None:
            _NOTES_TEMPLATE = sl.notes_slide.notes_placeholder._element
            break
    lst = prs.slides._sldIdLst
    orig = list(lst)
    assert len(orig) == 18, len(orig)
    old_arch = orig[9]
    assert "ARSITEKTUR" in "".join(sh.text_frame.text for sh in prs.slides[9].shapes if sh.has_text_frame)

    m = d["verify"]["models"]
    sa = model_slide(
        prs, d, imgs, "A", 1, "CNN Baseline", "Model A — CNN baseline: belajar dari nol",
        m["cnn_baseline"], "cnn_baseline_architecture.png",
        ["Conv–ReLU–MaxPool × 3 (32 / 64 / 128)", "AdaptiveAvgPool → Linear 128→64",
         "Dropout 0,3 → Linear 64→9", "Adam · lr 1e-3 · batch 32"],
        ("ATURAN", "Semua bobot dilatih dari nol; input 128 px, skala piksel [0, 1]."))
    notes(sa, "Model A: CNN kecil tiga blok konvolusi, sekitar 102 ribu parameter, dilatih dari nol. "
              "Jadi pembanding: seberapa jauh model sederhana tanpa pengetahuan awal.")
    p3 = d["pytest_p3"]
    sb = model_slide(
        prs, d, imgs, "B", 2, "MobileNetV3-Small", "Model B — MobileNetV3-Small: meminjam pengetahuan ImageNet",
        m["mobilenet_v3_small"], "mobilenetv3_small_architecture.png",
        ["Backbone torchvision, bobot ImageNet-1K", "Linear 576→1024 · Hardswish",
         "Dropout → Linear 1024→9", "AdamW · backbone beku, lalu fine-tune"],
        ("KONTRAK SAMA", f"[B, 3, H, W] → logits [B, 9] · CrossEntropyLoss · {p3[0]}/{p3[1]} pytest lulus."))
    notes(sb, "Model B: MobileNetV3-Small pretrained ImageNet, 1,5 juta parameter; awalnya backbone dibekukan "
              "sehingga hanya sekitar 600 ribu yang dilatih. Kontrak input-output sama dengan model A, jadi "
              "perbandingannya adil.")
    sc = conclusion_slide(prs, d)

    new_a, new_b, new_c = list(lst)[-3:]
    # remove old architecture slide
    lst.remove(old_arch)
    prs.part.drop_rel(old_arch.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"))
    for el in (new_a, new_b, new_c):
        lst.remove(el)
    # orig indices: 0..8 keep, [9 removed], 10..16 keep, 17 = closing
    seq = orig[:9] + [new_a, new_b] + orig[10:17] + [new_c, orig[17]]
    for el in list(lst):
        lst.remove(el)
    for el in seq:
        lst.append(el)

    total = len(prs.slides)
    pat = re.compile(r"^\d{2} / \d{2}$")  # page label only; epoch cells look like "30/30"
    for i, slide in enumerate(prs.slides, 1):
        for sh in slide.shapes:
            if sh.has_text_frame and pat.match(sh.text_frame.text):
                runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
                runs[0].text = f"{i:02d} / {total:02d}"
                for r in runs[1:]:
                    r.text = ""
    prs.save(str(DECK))
    print(f"Saved {DECK} ({total} slides)")


if __name__ == "__main__":
    main()
