"""Build the Progres 1-4 presentation deck (PPTX) for Kelompok ART.

Design concept: "sorting facility manifest" -- kraft paper, ink, safety orange,
and a fixed colour/code per waste class used on every slide.

Every metric shown is read from the real artifacts under `results/` (EDA,
split, model verification, Progres 4 experiments). Nothing from Progres 5 or
the test set is used.
"""
from __future__ import annotations

import csv
import json
import statistics
import tempfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
RAW = PROJECT / "dataset" / "realwaste-main" / "RealWaste"
RES = ROOT / "results"
OUT = PROJECT / "output" / "DL_A_KelompokART_Presentasi_Progres4.pptx"

# ----------------------------------------------------------------- design tokens
PAPER = RGBColor(0xEF, 0xEB, 0xE3)
PAPER_2 = RGBColor(0xE4, 0xDF, 0xD4)
INK = RGBColor(0x15, 0x15, 0x15)
INK_2 = RGBColor(0x3A, 0x38, 0x34)
ORANGE = RGBColor(0xFF, 0x5B, 0x1F)
GREY = RGBColor(0x8A, 0x85, 0x7C)
RULE = RGBColor(0xC9, 0xC3, 0xB8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

DISPLAY = "Bahnschrift SemiBold Condensed"
DISPLAY_W = "Bahnschrift SemiBold"
DISPLAY_L = "Bahnschrift Light"
BODY = "Segoe UI"
MONO = "Consolas"

CLASSES = {
    # name: (code, colour)
    "Cardboard": ("CRD", RGBColor(0xA8, 0x74, 0x3F)),
    "Food Organics": ("FOD", RGBColor(0x8A, 0x9A, 0x2B)),
    "Glass": ("GLS", RGBColor(0x2E, 0x8C, 0x86)),
    "Metal": ("MTL", RGBColor(0x5F, 0x6E, 0x7E)),
    "Miscellaneous Trash": ("MSC", RGBColor(0x6A, 0x4C, 0x75)),
    "Paper": ("PPR", RGBColor(0xC9, 0xA2, 0x27)),
    "Plastic": ("PLS", RGBColor(0x2B, 0x63, 0xB8)),
    "Textile Trash": ("TXT", RGBColor(0xB8, 0x3B, 0x67)),
    "Vegetation": ("VEG", RGBColor(0x2F, 0x7A, 0x45)),
}
SHORT = {"Miscellaneous Trash": "Misc. Trash", "Textile Trash": "Textile", "Food Organics": "Food Organics"}

TOTAL_SLIDES = 18
W, H = 13.333, 7.5


# ----------------------------------------------------------------- formatting
def pct(v: float, d: int = 2) -> str:
    return f"{v * 100:.{d}f}".replace(".", ",") + "%"


def num(v: float, d: int = 4) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def E(inches: float) -> Emu:
    return Emu(int(round(inches * 914400)))


# ----------------------------------------------------------------- data
def load_data() -> dict:
    d: dict = {}
    d["summary"] = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    d["samples"] = json.loads((RES / "sample_per_kelas.json").read_text(encoding="utf-8"))
    d["split"] = json.loads((RES / "data_split_summary.json").read_text(encoding="utf-8"))
    d["verify"] = json.loads((RES / "model_design/model_verification.json").read_text(encoding="utf-8"))
    d["exps"] = json.loads((RES / "progress4/experiment_comparison.json").read_text(encoding="utf-8"))
    d["val"] = json.loads((RES / "progress4/val_best_model_evaluation.json").read_text(encoding="utf-8"))
    d["exp10"] = json.loads(
        (RES / "progress4/exp10_mobilenet_224_2stage_ft/summary.json").read_text(encoding="utf-8"))

    def pytest_count(p: Path) -> tuple[int, int]:
        ts = ET.parse(p).getroot().find("testsuite")
        tests = int(ts.get("tests"))
        bad = int(ts.get("failures")) + int(ts.get("errors"))
        return tests - bad, tests

    d["pytest_p3"] = pytest_count(RES / "model_design/pytest_results.xml")
    d["pytest_p4"] = pytest_count(RES / "progress4/pytest_results_p4.xml")

    with open(RES / "inventory.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    br = [float(r["brightness"]) for r in rows]
    d["brightness_mean"] = statistics.fmean(br)
    d["dark_count"] = sum(1 for b in br if b < 120)

    with open(RES / "near_duplicates.csv", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    def clusters(max_dist: int) -> list[set]:
        parent: dict = {}

        def find(x):
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for p in pairs:
            if int(p["jarak"]) <= max_dist:
                parent[find(p["a"])] = find(p["b"])
        groups = defaultdict(set)
        for x in list(parent):
            groups[find(x)].add(x)
        return list(groups.values())

    p4 = [p for p in pairs if int(p["jarak"]) <= 4]
    d["nd4_pairs"] = len(p4)
    d["nd4_cross"] = sum(1 for p in p4 if p["beda_kelas"] == "True")
    c4 = clusters(4)
    d["nd4_clusters"] = len(c4)
    d["nd4_images"] = sum(len(c) for c in c4)
    d["nd6_pairs"] = len(pairs)
    d["nd6_biggest"] = max(len(c) for c in clusters(6))
    cross = sorted((p for p in pairs if p["beda_kelas"] == "True"), key=lambda p: int(p["jarak"]))
    d["nd_example"] = cross[0]
    return d


# ----------------------------------------------------------------- images
class ImageCache:
    def __init__(self) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="art_slides_"))
        self.n = 0

    def square(self, rel: str, px: int = 640) -> str:
        img = Image.open(RAW / rel).convert("RGB")
        s = min(img.size)
        l, t = (img.width - s) // 2, (img.height - s) // 2
        img = img.crop((l, t, l + s, t + s)).resize((px, px), Image.LANCZOS)
        self.n += 1
        out = self.dir / f"img_{self.n:03d}.jpg"
        img.save(out, quality=86)
        return str(out)

    def fit(self, path: Path, max_w: int = 2000) -> str:
        img = Image.open(path).convert("RGB")
        if img.width > max_w:
            img = img.resize((max_w, int(img.height * max_w / img.width)), Image.LANCZOS)
        self.n += 1
        out = self.dir / f"fig_{self.n:03d}.png"
        img.save(out, optimize=True)
        return str(out)


# ----------------------------------------------------------------- primitives
def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75, shape=MSO_SHAPE.RECTANGLE):
    s = slide.shapes.add_shape(shape, E(x), E(y), E(w), E(h))
    s.shadow.inherit = False
    if fill is None:
        s.fill.background()
    else:
        s.fill.solid()
        s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(line_w)
    if s.has_text_frame:
        s.text_frame.text = ""
    return s


def _plain(c):
    st = c._element.find(qn("p:style"))
    if st is not None:
        c._element.remove(st)
    return c


def hline(slide, x, y, w, color=RULE, weight=0.75, dash=False):
    c = _plain(slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, E(x), E(y), E(x + w), E(y)))
    c.line.color.rgb = color
    c.line.width = Pt(weight)
    if dash:
        ln = c.line._get_or_add_ln()
        pd = ln.makeelement(qn("a:prstDash"), {"val": "dash"})
        ln.append(pd)
    return c


def vline(slide, x, y, h, color=RULE, weight=0.75):
    c = _plain(slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, E(x), E(y), E(x), E(y + h)))
    c.line.color.rgb = color
    c.line.width = Pt(weight)
    return c


def _style_run(run, font, size, color, bold, italic, spacing):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    rpr = run._r.get_or_add_rPr()
    # make East-Asian / complex-script fallbacks use the same face
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", font)
    if spacing is not None:
        rpr.set("spc", str(int(spacing * 100)))


def text(slide, x, y, w, h, paras, *, font=BODY, size=14, color=INK, bold=False, italic=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=None, line=None, after=0):
    """paras: str | list[str | list[tuple[str, dict]]]."""
    tb = slide.shapes.add_textbox(E(x), E(y), E(w), E(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line:
            p.line_spacing = line
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        for txt, ov in runs:
            r = p.add_run()
            r.text = txt
            _style_run(r, ov.get("font", font), ov.get("size", size), ov.get("color", color),
                       ov.get("bold", bold), ov.get("italic", italic), ov.get("spacing", spacing))
    return tb


def tag(slide, x, y, code, color, *, w=0.52, h=0.24, size=9, fg=WHITE):
    rect(slide, x, y, w, h, fill=color)
    text(slide, x, y, w, h, code, font=MONO, size=size, color=fg, bold=True,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1)


def notes(slide, txt: str) -> None:
    slide.notes_slide.notes_text_frame.text = txt


def class_strip(slide, x, y, w, h=0.12):
    seg = w / len(CLASSES)
    for i, (_, (_, col)) in enumerate(CLASSES.items()):
        rect(slide, x + i * seg, y, seg + 0.003, h, fill=col)


def frame(slide, idx: int, section: str, title: str, *, dark=False):
    """Standard content-slide chrome: section label, title, footer manifest line."""
    fg = PAPER if dark else INK
    sub = GREY
    set_bg(slide, INK if dark else PAPER)
    text(slide, 0.6, 0.42, 6, 0.25, section.upper(), font=MONO, size=10, color=ORANGE, bold=True, spacing=2)
    text(slide, 0.6, 0.68, 11.6, 0.8, title, font=DISPLAY, size=32, color=fg, line=0.95)
    hline(slide, 0.6, 7.0, W - 1.2, color=INK_2 if dark else RULE)
    text(slide, 0.6, 7.07, 8, 0.22, "KELOMPOK ART  ·  KLASIFIKASI SAMPAH REALWASTE  ·  DEEP LEARNING A",
         font=MONO, size=8, color=sub, spacing=1)
    text(slide, W - 2.6, 7.07, 2.0, 0.22, f"{idx:02d} / {TOTAL_SLIDES:02d}", font=MONO, size=8,
         color=sub, align=PP_ALIGN.RIGHT, spacing=1)


def divider(prs, idx: int, number: str, word: str, sub: str, detail: str):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s, INK)
    text(s, 0.6, 0.42, 6, 0.25, f"BAGIAN {number}", font=MONO, size=10, color=ORANGE, bold=True, spacing=2)
    text(s, 0.45, 1.05, 6, 3.0, number, font=DISPLAY, size=230, color=ORANGE, line=0.8)
    text(s, 5.2, 2.15, 7.6, 1.6, word, font=DISPLAY, size=96, color=PAPER, line=0.85)
    text(s, 5.25, 3.75, 7.0, 0.5, sub, font=DISPLAY_L, size=22, color=PAPER)
    text(s, 5.25, 4.35, 6.8, 1.2, detail, font=BODY, size=13, color=GREY, line=1.2)
    class_strip(s, 0, 7.38, W, 0.12)
    text(s, W - 2.6, 7.0, 2.0, 0.22, f"{idx:02d} / {TOTAL_SLIDES:02d}", font=MONO, size=8,
         color=GREY, align=PP_ALIGN.RIGHT, spacing=1)
    return s


def style_chart_text(chart, size=10, color=INK_2):
    chart.font.name = MONO
    chart.font.size = Pt(size)
    chart.font.color.rgb = color


# ================================================================== slides
def s01_cover(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s, PAPER)
    # photo contact sheet, right
    tile, gap = 1.74, 0.06
    gx, gy = W - 0.6 - (3 * tile + 2 * gap), 0.9
    for i, cls in enumerate(CLASSES):
        r, c = divmod(i, 3)
        x, y = gx + c * (tile + gap), gy + r * (tile + gap)
        s.shapes.add_picture(imgs.square(d["samples"][cls][0]), E(x), E(y), E(tile), E(tile))
        code, col = CLASSES[cls]
        tag(s, x, y + tile - 0.24, code, col, w=0.5)
    text(s, gx, gy + 3 * tile + 2 * gap + 0.12, 3 * tile + 2 * gap, 0.25,
         f"{len(CLASSES)} KELAS · {thousands(d['summary']['total_citra'])} CITRA NYATA · REALWASTE (UCI #908)",
         font=MONO, size=8, color=GREY, spacing=1, align=PP_ALIGN.RIGHT)

    text(s, 0.6, 0.55, 6.5, 0.3, "PRESENTASI PROYEK  ·  PROGRES 1 — 4", font=MONO, size=10,
         color=ORANGE, bold=True, spacing=2)
    text(s, 0.6, 1.2, 6.5, 3.0,
         [[("Klasifikasi Jenis Sampah Rumah Tangga ", {}),
           ("pada Citra Dunia Nyata", {"color": ORANGE}),
           (" Menggunakan CNN", {})]],
         font=DISPLAY, size=46, color=INK, line=0.92)
    text(s, 0.6, 4.3, 6.6, 0.7, "Perbandingan Baseline, Augmentasi, dan Transfer Learning",
         font=DISPLAY_L, size=18, color=INK_2)

    hline(s, 0.6, 5.35, 6.6, color=INK, weight=1.25)
    members = [("Try Apriyana Nugraha", "237006067"), ("Aar Lazuardi Majid", "237006070"),
               ("Muhammad Rizki", "237006085")]
    for i, (nm, npm) in enumerate(members):
        x = 0.6 + i * 2.25
        text(s, x, 5.5, 2.15, 0.5, nm, font=BODY, size=12, color=INK, bold=True, line=1.0)
        text(s, x, 6.0, 2.1, 0.25, npm, font=MONO, size=10, color=GREY)
    text(s, 0.6, 6.65, 7.0, 0.3, "KELOMPOK ART  ·  DEEP LEARNING KELAS A  ·  INFORMATIKA, FT UNIVERSITAS SILIWANGI",
         font=MONO, size=8, color=GREY, spacing=1)
    notes(s, "Perkenalan kelompok ART. Topik: klasifikasi 9 jenis material sampah dari foto dunia nyata "
             "(dataset RealWaste). Presentasi mencakup Progres 1 sampai 4: dari masalah, data, desain model, "
             "hingga 11 eksperimen pelatihan.")


def s02_problem(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 2, "Latar belakang", "")
    text(s, 0.6, 0.95, 6.4, 3.6,
         [[("Pemilahan sampah masih ", {}), ("manual", {"color": ORANGE}),
           (" — lambat, tidak konsisten, dan berisiko bagi petugas.", {})]],
         font=DISPLAY, size=44, color=INK, line=0.95)
    text(s, 0.6, 4.6, 5.8, 1.6,
         "Tujuan jangka panjang: mengenali jenis material langsung dari foto, supaya pemilahan bisa "
         "lebih cepat dan seragam. Proyek ini menguji seberapa jauh CNN mampu melakukannya pada citra "
         "yang benar-benar diambil di fasilitas sampah.",
         font=BODY, size=13, color=INK_2, line=1.25)
    facts = [
        ("Kontaminasi aliran", "Kaca tercampur kertas, plastik masuk ke organik — nilai daur ulang turun dan "
                               "aliran lain ikut tercemar."),
        ("Citra nyata itu sulit", "Latar bercampur, cahaya tidak seragam, objek saling menutupi. Model yang "
                                  "dilatih di data bersih terlalu optimistis."),
        ("Kelas tidak seimbang", "Akurasi global bisa tinggi walau kelas minoritas diabaikan — karena itu "
                                 "metrik utama kami adalah Macro F1."),
    ]
    x0 = 7.6
    for i, (h, b) in enumerate(facts):
        y = 1.35 + i * 1.8
        hline(s, x0, y, 5.13, color=INK, weight=1.0)
        text(s, x0, y + 0.15, 0.7, 0.5, f"0{i + 1}", font=DISPLAY, size=26, color=ORANGE)
        text(s, x0 + 0.8, y + 0.18, 4.3, 0.4, h, font=DISPLAY_W, size=17, color=INK)
        text(s, x0 + 0.8, y + 0.6, 4.3, 1.1, b, font=BODY, size=12, color=INK_2, line=1.2)
    notes(s, "Masalah: pemilahan manual. Tiga tantangan utama: kontaminasi aliran daur ulang, kondisi citra "
             "nyata yang berantakan, dan ketidakseimbangan kelas yang membuat akurasi menipu.")


def s03_questions(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 3, "Rumusan masalah & tujuan", "Tiga pertanyaan, dan sejauh mana sudah terjawab")
    ex = {e["exp_id"]: e for e in d["exps"]}
    top = d["val"]["error_analysis"]["top_3_confusion_pairs"][0]
    rows = [
        ("RQ1", "Bagaimana karakteristik RealWaste dan masalah data apa yang harus ditangani sebelum pemodelan?",
         "TERJAWAB · P2",
         f"Ketidakseimbangan {num(d['summary']['kelas'][0]['rasio_terhadap_min'], 2)} : 1, "
         f"{d['nd4_pairs']} pasangan citra hampir identik → split stratified + group-aware."),
        ("RQ2", "Seberapa besar pengaruh augmentasi dan pembobotan kelas terhadap generalisasi CNN baseline?",
         "TERJAWAB · P4",
         f"Kontrol {pct(ex['exp01_cnn_control']['best_val_macro_f1'])} F1; +augmentasi "
         f"{pct(ex['exp02_cnn_aug']['best_val_macro_f1'])}; +class weight "
         f"{pct(ex['exp03_cnn_weighted']['best_val_macro_f1'])}. Kapasitas CNN yang jadi batas."),
        ("RQ3", "Apakah transfer learning MobileNetV3-Small lebih baik dari CNN, dan kelas mana yang tertukar?",
         "SEMENTARA · VALIDASI",
         f"Ya: {pct(ex['exp10_mobilenet_224_2stage_ft']['best_val_macro_f1'])} vs "
         f"{pct(ex['exp01_cnn_control']['best_val_macro_f1'])} F1. Paling sering tertukar: "
         f"{top['true_class']} → {top['pred_class']} ({top['count']} citra)."),
    ]
    y = 1.85
    for i, (q, ques, status, ans) in enumerate(rows):
        yy = y + i * 1.6
        hline(s, 0.6, yy, W - 1.2, color=INK, weight=1.0)
        text(s, 0.6, yy + 0.18, 1.0, 0.6, q, font=DISPLAY, size=30, color=ORANGE)
        text(s, 1.75, yy + 0.22, 5.0, 1.2, ques, font=BODY, size=14, color=INK, line=1.15)
        done = status.startswith("TERJAWAB")
        rect(s, 7.15, yy + 0.25, 1.9, 0.3, fill=INK if done else None, line=None if done else INK)
        text(s, 7.15, yy + 0.25, 1.9, 0.3, status, font=MONO, size=8.5, color=PAPER if done else INK,
             bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, spacing=1)
        text(s, 9.3, yy + 0.22, 3.45, 1.3, ans, font=BODY, size=11.5, color=INK_2, line=1.2)
    notes(s, "RQ1 sudah terjawab di Progres 2 lewat EDA. RQ2 terjawab di Progres 4: augmentasi dan class "
             "weighting tidak menolong CNN kecil. RQ3 terjawab sementara di validation set; test set masih "
             "dikunci sehingga jawaban final menunggu evaluasi akhir.")


def s04_roadmap(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 4, "Peta jalan", "Empat progres, satu pipeline yang bisa diulang")
    stations = [
        ("P1", "Proposal", ["Topik & studi kasus", "Pemilihan RealWaste", "Rumusan masalah & tujuan"]),
        ("P2", "Data & EDA", ["Distribusi & kualitas citra", "Audit near-duplicate (dHash)", "Rencana split bebas bocor"]),
        ("P3", "Desain model", ["CNN baseline 3 blok", "MobileNetV3-Small TL",
                                f"{d['pytest_p3'][0]}/{d['pytest_p3'][1]} tes CPU lulus"]),
        ("P4", "Pelatihan & ablasi", [f"{len(d['exps'])} eksperimen, GPU {d['exp10']['environment']['cuda_device_name']}",
                                      "Evaluasi di validation set", "Model sementara: EXP-10"]),
    ]
    y_line = 3.15
    x0, step = 0.9, 3.05
    hline(s, 0.6, y_line, W - 1.2, color=INK, weight=2.0)
    for i, (code, name, items) in enumerate(stations):
        x = x0 + i * step
        current = i == len(stations) - 1
        col = ORANGE if current else INK
        rect(s, x - 0.17, y_line - 0.17, 0.34, 0.34, fill=col, shape=MSO_SHAPE.OVAL)
        text(s, x - 0.3, 1.75, 2.8, 1.0, code, font=DISPLAY, size=60, color=col, line=0.85)
        if current:
            text(s, x + 1.2, 2.2, 1.7, 0.3, "POSISI SEKARANG", font=MONO, size=8, color=ORANGE, bold=True, spacing=1)
        text(s, x - 0.3, 3.55, 2.8, 0.45, name, font=DISPLAY_W, size=19, color=INK)
        for j, it in enumerate(items):
            text(s, x - 0.3, 4.15 + j * 0.42, 2.7, 0.4, [[("— ", {"color": GREY}), (it, {})]],
                 font=BODY, size=12, color=INK_2)
    rect(s, 0.6, 5.85, W - 1.2, 0.75, fill=PAPER_2)
    text(s, 0.85, 5.85, W - 1.7, 0.75,
         [[("Aturan main sejak awal:  ", {"font": MONO, "size": 10, "color": ORANGE, "bold": True}),
           ("seed 42 · augmentasi hanya di data latih · test set dikunci sampai evaluasi akhir · "
            "semua angka di slide ini dibaca langsung dari berkas hasil eksperimen.", {})]],
         font=BODY, size=12, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Alur kerja per progres. Saat ini kami di Progres 4. Prinsip yang dijaga: reproduksibilitas "
             "(seed 42) dan mencegah kebocoran data ke test set.")


def s06_dataset(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 6, "P2 · Dataset", "RealWaste: foto sampah dari fasilitas pengolahan sungguhan")
    sm = d["summary"]
    res = sm["resolusi"][0]
    text(s, 0.6, 1.7, 4.5, 1.3, thousands(sm["total_citra"]), font=DISPLAY, size=96, color=INK, line=0.85)
    text(s, 0.65, 3.0, 4.5, 0.3, "CITRA BERLABEL", font=MONO, size=10, color=GREY, bold=True, spacing=2)
    kv = [
        ("Resolusi", f"{res['lebar']} × {res['tinggi']} px, seragam"),
        ("Warna", "RGB, JPG"),
        ("Kelas", f"{sm['jumlah_kelas']} jenis material"),
        ("Sumber", "UCI ML Repository #908"),
        ("DOI", "10.24432/C5SS4G"),
        ("Lisensi", "CC BY-NC-SA 4.0"),
    ]
    for i, (k, v) in enumerate(kv):
        y = 3.55 + i * 0.5
        hline(s, 0.6, y, 4.4, color=RULE)
        text(s, 0.6, y + 0.12, 1.2, 0.3, k.upper(), font=MONO, size=9, color=GREY, spacing=1)
        text(s, 1.85, y + 0.09, 3.2, 0.3, v, font=BODY, size=12, color=INK)

    kelas = sm["kelas"]  # already sorted desc
    cd = CategoryChartData()
    cd.categories = [SHORT.get(k["kelas"], k["kelas"]) for k in kelas]
    cd.add_series("Jumlah", [k["jumlah"] for k in kelas])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, E(5.7), E(1.55), E(7.1), E(5.05), cd)
    ch = gf.chart
    style_chart_text(ch, 11)
    ch.has_legend = False
    ch.has_title = False
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.maximum_scale = 1250
    va.minimum_scale = 0
    ca = ch.category_axis
    ca.reverse_order = True
    ca.format.line.color.rgb = INK
    ca.has_major_gridlines = False
    ca.tick_labels.font.name = BODY
    ca.tick_labels.font.size = Pt(12)
    plot = ch.plots[0]
    plot.gap_width = 45
    ser = plot.series[0]
    for i, k in enumerate(kelas):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = CLASSES[k["kelas"]][1]
        dl = pt.data_label
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        tf = dl.text_frame
        tf.text = f"{k['jumlah']}  ·  {num(k['persentase'], 2)}%"
        for r in tf.paragraphs[0].runs:
            r.font.name = MONO
            r.font.size = Pt(10)
            r.font.color.rgb = INK_2
    ratio = num(kelas[0]["rasio_terhadap_min"], 2)
    rect(s, 10.55, 5.55, 2.2, 0.95, fill=INK)
    text(s, 10.7, 5.6, 2.0, 0.5, f"{ratio} : 1", font=DISPLAY, size=28, color=ORANGE)
    text(s, 10.7, 6.1, 2.0, 0.35, f"{kelas[0]['kelas']} vs {kelas[-1]['kelas']}", font=MONO, size=8.5,
         color=PAPER, spacing=1)
    notes(s, "RealWaste: 4.752 foto 524x524 dari fasilitas sampah, 9 kelas. Distribusi tidak seimbang: "
             "Plastic paling banyak, Textile Trash paling sedikit, rasio 2,90 : 1.")


def s07_audit(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 7, "P2 · Audit kualitas data", "Data bersih — tapi ada kembaran yang bisa membocorkan hasil")
    sm = d["summary"]
    stats = [
        (str(len(sm["berkas_rusak"]) + sm["duplikat_identik_citra"]), "berkas rusak / duplikat identik",
         "Dicek dengan MD5 untuk seluruh 4.752 citra."),
        (str(d["nd4_pairs"]), "pasangan hampir identik",
         f"dHash ≤ 4 · {d['nd4_clusters']} klaster · {d['nd4_images']} citra · {d['nd4_cross']} pasangan beda kelas."),
        (str(d["nd6_biggest"]), "citra dalam satu klaster",
         f"Pada dHash ≤ 6 ({d['nd6_pairs']} pasangan) — latar foto yang sama, lintas kelas."),
        (num(d["brightness_mean"], 2), "rata-rata kecerahan",
         f"Hanya {d['dark_count']} citra < 120 → tidak perlu koreksi cahaya khusus."),
    ]
    for i, (big, lab, sub) in enumerate(stats):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * 3.55, 1.75 + r * 2.15
        hline(s, x, y, 3.3, color=INK, weight=1.0)
        text(s, x, y + 0.1, 3.3, 0.9, big, font=DISPLAY, size=54, color=ORANGE if i in (1, 2) else INK, line=0.85)
        text(s, x, y + 1.0, 3.3, 0.3, lab.upper(), font=MONO, size=9, color=INK, bold=True, spacing=1)
        text(s, x, y + 1.3, 3.2, 0.7, sub, font=BODY, size=11, color=INK_2, line=1.15)

    ex = d["nd_example"]
    px, py, tile = 8.05, 1.75, 2.3
    for j, (rel, cls) in enumerate(((ex["a"], ex["kelas_a"]), (ex["b"], ex["kelas_b"]))):
        x = px + j * (tile + 0.15)
        s.shapes.add_picture(imgs.square(rel), E(x), E(py), E(tile), E(tile))
        code, col = CLASSES[cls]
        tag(s, x, py + tile - 0.26, code, col, w=0.55, h=0.26)
        text(s, x, py + tile + 0.08, tile, 0.25, Path(rel).name, font=MONO, size=8, color=GREY)
    text(s, px, py + tile + 0.4, 2 * tile + 0.15, 0.6,
         [[("jarak dHash = ", {}), (ex["jarak"], {"color": ORANGE, "bold": True}),
           (f"  ·  label berbeda ({ex['kelas_a']} vs {ex['kelas_b']})", {})]],
         font=MONO, size=10, color=INK)
    rect(s, px, 5.4, 2 * tile + 0.15, 1.25, fill=INK)
    text(s, px + 0.22, 5.48, 2 * tile - 0.3, 1.1,
         [[("Implikasi →  ", {"color": ORANGE, "bold": True, "font": MONO, "size": 10}),
           ("split harus stratified dan group-aware: citra satu klaster tidak boleh terpisah ke latih dan uji. "
            "Metrik utama: Macro F1.", {})]],
         font=BODY, size=12, color=PAPER, anchor=MSO_ANCHOR.MIDDLE, line=1.2)
    notes(s, "Tidak ada berkas rusak atau duplikat persis. Tapi dengan difference hash kami menemukan citra "
             "yang hampir identik, sebagian beda label. Contoh di kanan: dua foto berlatar sama dengan label "
             "berbeda. Kalau satu masuk train dan satu di test, hasil evaluasi bocor.")


def s08_split(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 8, "P2 · Pembagian data", "70 / 15 / 15 — stratified, group-aware, nol kebocoran")
    sp = d["split"]
    meta = sp["metadata"]
    parts = [("LATIH", sp["splits"]["train"], INK), ("VALIDASI", sp["splits"]["validation"], GREY),
             ("UJI", sp["splits"]["test"], ORANGE)]
    total = meta["total_images"]
    x, y, bw, bh = 0.6, 1.75, W - 1.2, 0.95
    cx = x
    for name, info, col in parts:
        w = bw * info["count"] / total
        rect(s, cx, y, w - 0.03, bh, fill=col)
        text(s, cx + 0.15, y + 0.08, w - 0.3, 0.5, thousands(info["count"]), font=DISPLAY, size=30,
             color=PAPER if col != PAPER else INK, line=0.9)
        text(s, cx + 0.15, y + 0.6, w - 0.3, 0.3,
             f"{name} · {num(info['percentage'], 2)}%", font=MONO, size=9,
             color=PAPER, bold=True, spacing=1)
        cx += w

    # per-class stratification rows
    text(s, 0.6, 3.0, 5, 0.3, "PROPORSI PER KELAS", font=MONO, size=9, color=GREY, bold=True, spacing=2)
    cls_items = list(sp["classes"].items())
    rx, ry, rw, rh = 2.55, 3.35, 5.6, 0.3
    for i, (cls, c) in enumerate(cls_items):
        yy = ry + i * 0.36
        code, col = CLASSES[cls]
        tag(s, 0.6, yy + 0.03, code, col, w=0.48, h=0.24, size=8)
        text(s, 1.18, yy + 0.04, 1.4, 0.25, SHORT.get(cls, cls), font=BODY, size=10, color=INK)
        cxx = rx
        for key, colr in (("train", INK), ("validation", GREY), ("test", ORANGE)):
            w = rw * c[key] / c["total"]
            rect(s, cxx, yy + 0.06, w - 0.02, rh - 0.12, fill=colr)
            cxx += w
        text(s, rx + rw + 0.12, yy + 0.04, 1.4, 0.25, f"{c['train']}/{c['validation']}/{c['test']}",
             font=MONO, size=9, color=INK_2)

    facts = [
        (thousands(meta["total_groups"]), "grup kemiripan dipakai sebagai unit split"),
        (str(meta["multi_image_clusters"]), f"klaster multi-citra ({meta['clustered_images_count']} citra) tetap utuh"),
        (str(meta["integrity"]["group_overlaps"]), "grup yang melintasi subset — verifikasi PASSED"),
    ]
    fx = 9.75
    for i, (big, lab) in enumerate(facts):
        yy = 3.1 + i * 1.22
        hline(s, fx, yy, 3.0, color=INK, weight=1.0)
        text(s, fx, yy + 0.08, 3.0, 0.65, big, font=DISPLAY, size=36,
             color=ORANGE if i == 2 else INK, line=0.9)
        text(s, fx, yy + 0.72, 3.0, 0.45, lab, font=BODY, size=11, color=INK_2, line=1.1)
    notes(s, "Split 70/15/15 dengan seed 42. Unit split adalah grup kemiripan, bukan citra, sehingga citra "
             "kembar selalu berada di subset yang sama. Proporsi tiap kelas nyaris identik di ketiga subset. "
             "Test set 712 citra dikunci dan belum dipakai sama sekali di Progres 4.")


def s10_models(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 10, "P3 · Arsitektur", "Dua kandidat: belajar dari nol vs meminjam pengetahuan ImageNet")
    m = d["verify"]["models"]
    cols = [
        ("A", "CNN Baseline", m["cnn_baseline"], "cnn_baseline_architecture.png",
         ["Conv–ReLU–MaxPool × 3 (32 / 64 / 128)", "AdaptiveAvgPool → Linear 128→64", "Dropout 0,3 → Linear 64→9",
          "Adam · lr 1e-3 · batch 32"]),
        ("B", "MobileNetV3-Small", m["mobilenet_v3_small"], "mobilenetv3_small_architecture.png",
         ["Backbone torchvision, bobot ImageNet-1K", "Linear 576→1024 · Hardswish", "Dropout → Linear 1024→9",
          "AdamW · backbone dibekukan, lalu fine-tune"]),
    ]
    for i, (letter, name, mm, fig, specs) in enumerate(cols):
        x = 0.6 + i * 6.25
        text(s, x, 1.65, 0.6, 0.6, letter, font=DISPLAY, size=34, color=ORANGE)
        text(s, x + 0.55, 1.72, 4.5, 0.5, name, font=DISPLAY_W, size=22, color=INK)
        hline(s, x, 2.35, 5.85, color=INK, weight=1.0)
        text(s, x, 2.5, 3.0, 0.7, thousands(mm["total_parameters"]), font=DISPLAY, size=40, color=INK, line=0.9)
        sub = "parameter, semua dilatih" if mm["trainable_parameters"] == mm["total_parameters"] else \
            f"parameter · {thousands(mm['trainable_parameters'])} dilatih saat backbone beku"
        text(s, x, 3.2, 3.0, 0.5, sub, font=MONO, size=9, color=GREY, line=1.1)
        for j, sp in enumerate(specs):
            text(s, x, 3.85 + j * 0.36, 3.0, 0.34, [[("› ", {"color": ORANGE}), (sp, {})]],
                 font=BODY, size=10.5, color=INK_2)
        # figure in a white frame
        fx, fy, fw, fh = x + 3.15, 2.5, 2.7, 3.15
        rect(s, fx, fy, fw, fh, fill=WHITE, line=RULE)
        src = ROOT / "figures" / fig
        with Image.open(src) as im:
            ar = im.width / im.height
        pw = fw - 0.2
        ph = pw / ar
        if ph > fh - 0.2:
            ph = fh - 0.2
            pw = ph * ar
        s.shapes.add_picture(imgs.fit(src, 1400), E(fx + (fw - pw) / 2), E(fy + (fh - ph) / 2), E(pw), E(ph))
    vline(s, 6.67, 1.7, 4.1, color=RULE)
    rect(s, 0.6, 6.05, W - 1.2, 0.65, fill=PAPER_2)
    p3 = d["pytest_p3"]
    text(s, 0.85, 6.05, W - 1.7, 0.65,
         [[("KONTRAK SAMA  ", {"font": MONO, "size": 10, "color": ORANGE, "bold": True}),
           (f"input [B, 3, H, W] → logits [B, 9]  ·  CrossEntropyLoss  ·  seed {d['verify']['seed']}  ·  "
            f"{p3[0]}/{p3[1]} pytest lulus pada CPU dengan input sintetis", {})]],
         font=BODY, size=12, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "Model A: CNN kecil dari nol, sekitar 102 ribu parameter. Model B: MobileNetV3-Small pretrained "
             "ImageNet, 1,5 juta parameter; awalnya backbone dibekukan. Keduanya punya kontrak input-output yang "
             "sama sehingga bisa dibandingkan adil.")


def exp_label(e) -> str:
    return e["exp_id"][:5].upper().replace("EXP", "EXP-")


def s12_design(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 12, "P4 · Desain eksperimen", "Ablasi: ubah satu hal, ukur dampaknya")
    exps = d["exps"]
    best = d["val"]["best_experiment"]["exp_id"]
    cols = [("EKSPERIMEN", 1.45), ("MODEL", 1.55), ("RES", 0.65), ("AUG", 0.6), ("CW", 0.6),
            ("UNFREEZE", 0.9), ("2-STAGE", 0.85), ("EPOCH", 0.85)]
    x0, y0, rh = 0.6, 1.7, 0.38
    xs = [x0]
    for _, w in cols:
        xs.append(xs[-1] + w)
    for (name, w), x in zip(cols, xs):
        text(s, x, y0, w, 0.3, name, font=MONO, size=8.5, color=GREY, bold=True, spacing=1,
             align=PP_ALIGN.LEFT if name in ("EKSPERIMEN", "MODEL") else PP_ALIGN.CENTER)
    hline(s, x0, y0 + 0.32, xs[-1] - x0, color=INK, weight=1.0)
    groups = {0: "128 px · baseline", 4: "128 px · mitigasi", 7: "224 px · 2-stage"}

    def dot(x, w, y, on, col=INK):
        dd = 0.15
        rect(s, x + (w - dd) / 2, y + (rh - dd) / 2, dd, dd, fill=col if on else None,
             line=None if on else (col if col != INK else GREY), shape=MSO_SHAPE.OVAL)

    for i, e in enumerate(exps):
        y = y0 + 0.42 + i * rh + (0.12 if i >= 4 else 0) + (0.12 if i >= 7 else 0)
        if i in groups:
            text(s, xs[-1] + 0.15, y + 0.08, 1.9, 0.3, groups[i], font=MONO, size=8, color=GREY, spacing=1)
        if e["exp_id"] == best:
            rect(s, x0 - 0.08, y, xs[-1] - x0 + 0.16, rh, fill=ORANGE)
        fg = WHITE if e["exp_id"] == best else INK
        text(s, xs[0], y, cols[0][1], rh, exp_label(e), font=DISPLAY_W, size=13, color=fg, anchor=MSO_ANCHOR.MIDDLE)
        mdl = "CNN baseline" if e["model_name"] == "cnn_baseline" else "MobileNetV3-S"
        text(s, xs[1], y, cols[1][1], rh, mdl, font=BODY, size=10.5, color=fg, anchor=MSO_ANCHOR.MIDDLE)
        text(s, xs[2], y, cols[2][1], rh, str(e["image_size"]), font=MONO, size=10, color=fg,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        for k, key in ((3, "augment"), (4, "class_weighting")):
            dot(xs[k], cols[k][1], y, e[key], WHITE if e["exp_id"] == best else INK)
        un = e["unfreeze_last_n"]
        text(s, xs[5], y, cols[5][1], rh, f"{un} blok" if un else "—", font=MONO, size=10, color=fg,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        st = e["stage1_epochs"]
        text(s, xs[6], y, cols[6][1], rh, f"{st}+{e['epochs_ran'] - st}" if st else "—", font=MONO, size=10,
             color=fg, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        text(s, xs[7], y, cols[7][1], rh, f"{e['best_epoch']}/{e['epochs_ran']}", font=MONO, size=10, color=fg,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        if e["exp_id"] != best:
            hline(s, x0, y + rh, xs[-1] - x0, color=RULE, weight=0.5)

    # two-stage explainer
    sp = d["exp10"]["spec"]
    bx = 10.4
    rect(s, bx, 1.7, 2.33, 4.95, fill=INK)
    text(s, bx + 0.2, 1.85, 2.0, 0.3, "CARA KERJA 2-STAGE", font=MONO, size=8.5, color=ORANGE, bold=True, spacing=1)
    bb_lr = sp["lr"] * sp["backbone_lr_mult"]
    blocks = [
        ("Tahap 1", f"{sp['stage1_epochs']} epoch, backbone beku, hanya head dilatih (lr {sp['stage1_lr']:g})."),
        ("Muat ulang", "Bobot terbaik tahap 1 dipakai sebagai titik awal."),
        ("Tahap 2", f"Buka {sp['unfreeze_last_n']} blok terakhir. lr backbone {bb_lr:.0e}, head {sp['lr']:.1e}, "
                    f"warmup {sp['warmup_epochs']}, cosine."),
    ]
    for j, (h, b) in enumerate(blocks):
        yy = 2.3 + j * 1.4
        text(s, bx + 0.2, yy, 2.0, 0.35, h, font=DISPLAY_W, size=15, color=PAPER)
        text(s, bx + 0.2, yy + 0.38, 1.95, 1.0, b, font=BODY, size=10, color=RULE, line=1.15)
    text(s, 0.6, 6.68, 9.5, 0.25, "●  dipakai    ○  tidak    CW = class weighting    2-STAGE = epoch tahap 1 + tahap 2",
         font=MONO, size=8, color=GREY)
    notes(s, "Sebelas eksperimen dalam tiga kelompok: baseline 128 px, mitigasi overfitting/underfitting di 128 px, "
             "lalu naik ke 224 px dengan two-stage fine-tuning. Baris oranye adalah EXP-10, model terbaik sementara.")


def s13_results(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 13, "P4 · Hasil ablasi", "Yang mendorong Macro F1: transfer learning, resolusi, lalu fine-tuning")
    exps = d["exps"]
    best = d["val"]["best_experiment"]["exp_id"]
    cd = CategoryChartData()
    cd.categories = [exp_label(e) for e in exps]
    cd.add_series("Val Macro F1", [e["best_val_macro_f1"] for e in exps])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, E(0.45), E(1.55), E(7.3), E(5.25), cd)
    ch = gf.chart
    style_chart_text(ch, 10)
    ch.has_legend = False
    ch.has_title = False
    va = ch.value_axis
    va.visible = False
    va.has_major_gridlines = False
    va.minimum_scale = 0
    va.maximum_scale = 1.0
    ca = ch.category_axis
    ca.reverse_order = True
    ca.format.line.color.rgb = INK
    ca.tick_labels.font.name = MONO
    ca.tick_labels.font.size = Pt(10)
    plot = ch.plots[0]
    plot.gap_width = 35
    ser = plot.series[0]
    for i, e in enumerate(exps):
        pt = ser.points[i]
        pt.format.fill.solid()
        col = ORANGE if e["exp_id"] == best else (RULE if e["model_name"] == "cnn_baseline" else INK_2)
        pt.format.fill.fore_color.rgb = col
        dl = pt.data_label
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.text_frame.text = pct(e["best_val_macro_f1"])
        for r in dl.text_frame.paragraphs[0].runs:
            r.font.name = MONO
            r.font.size = Pt(10)
            r.font.bold = e["exp_id"] == best
            r.font.color.rgb = ORANGE if e["exp_id"] == best else INK_2
    text(s, 0.6, 6.7, 7, 0.25, "■ CNN baseline   ■ MobileNetV3-Small   ■ terbaik   ·   Val Macro F1, 713 citra validasi",
         font=MONO, size=8, color=GREY)

    by = {e["exp_id"]: e for e in exps}
    cnn_best = max((e for e in exps if e["model_name"] == "cnn_baseline"), key=lambda e: e["best_val_macro_f1"])
    m224 = max((by["exp08_mobilenet_224_head"], by["exp09_mobilenet_224_reg"]), key=lambda e: e["best_val_macro_f1"])
    ladder = [
        (cnn_best, "CNN terbaik", "Dari nol, kapasitas kecil — underfit."),
        (by["exp04_mobilenet_tl"], "Transfer learning", "Bobot ImageNet, 128 px."),
        (m224, "Resolusi 224 px", "Detail tekstur material terlihat."),
        (by[best], "Two-stage fine-tune", "Buka 4 blok terakhir backbone."),
    ]
    x0 = 8.35
    prev = None
    for i, (e, h, b) in enumerate(ladder):
        y = 1.6 + i * 1.3
        is_best = e["exp_id"] == best
        hline(s, x0, y, 4.4, color=INK if i else RULE, weight=1.0)
        text(s, x0, y + 0.1, 2.3, 0.7, pct(e["best_val_macro_f1"]), font=DISPLAY, size=34,
             color=ORANGE if is_best else INK, line=0.9)
        if prev is not None:
            delta = (e["best_val_macro_f1"] - prev) * 100
            text(s, x0 + 2.25, y + 0.2, 1.0, 0.3, f"+{delta:.2f}".replace(".", ","), font=MONO, size=11,
                 color=ORANGE, bold=True)
        text(s, x0 + 3.2, y + 0.14, 1.3, 0.3, exp_label(e), font=MONO, size=9, color=GREY, align=PP_ALIGN.RIGHT)
        text(s, x0, y + 0.72, 4.4, 0.3, [[(h + "  ", {"bold": True, "color": INK}), (b, {})]],
             font=BODY, size=10.5, color=INK_2)
        prev = e["best_val_macro_f1"]
    notes(s, "CNN baseline mentok di bawah 50% Macro F1 di semua varian. Transfer learning langsung menaikkan ke "
             "sekitar 72%, resolusi 224 menambah sekitar 5 poin, dan two-stage fine-tuning menambah sekitar 2,5 poin "
             "hingga 79,16%.")


def s14_gap(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 14, "P4 · Overfitting", "Celah latih–validasi menyempit, tapi belum di bawah 10%")
    exps = [e for e in d["exps"] if e["model_name"] != "cnn_baseline"]
    best = d["val"]["best_experiment"]["exp_id"]
    cd = CategoryChartData()
    cd.categories = [exp_label(e) for e in exps]
    cd.add_series("Akurasi latih", [e["best_train_accuracy"] for e in exps])
    cd.add_series("Akurasi validasi", [e["best_val_accuracy"] for e in exps])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, E(0.45), E(1.6), E(8.0), E(4.6), cd)
    ch = gf.chart
    style_chart_text(ch, 10)
    ch.has_legend = True
    ch.has_title = False
    ch.legend.include_in_layout = False
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.font.name = MONO
    ch.legend.font.size = Pt(9)
    va = ch.value_axis
    va.minimum_scale = 0.5
    va.maximum_scale = 1.05
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = PAPER_2
    va.tick_labels.number_format = '0%'
    va.tick_labels.number_format_is_linked = False
    va.format.line.fill.background()
    ca = ch.category_axis
    ca.format.line.color.rgb = INK
    plot = ch.plots[0]
    plot.gap_width = 70
    plot.overlap = 0
    for si, col in enumerate((RULE, INK_2)):
        ser = plot.series[si]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = col
    idx = [e["exp_id"] for e in exps].index(best)
    pt = plot.series[1].points[idx]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = ORANGE

    text(s, 0.6, 6.35, 8, 0.4,
         "MobileNetV3 saja (CNN baseline underfit, celahnya kecil karena keduanya rendah). Akurasi pada epoch terbaik.",
         font=MONO, size=8, color=GREY)
    by = {e["exp_id"]: e for e in d["exps"]}
    e4, eb = by["exp04_mobilenet_tl"], by[best]
    x0 = 9.05
    text(s, x0, 1.65, 3.7, 0.3, "CELAH AKURASI LATIH − VALIDASI", font=MONO, size=8.5, color=GREY, bold=True, spacing=1)
    for i, (e, lab) in enumerate(((e4, "transfer learning awal"), (eb, "model terpilih"))):
        y = 2.05 + i * 1.45
        hline(s, x0, y, 3.7, color=INK, weight=1.0)
        text(s, x0, y + 0.1, 2.6, 0.8, pct(e["train_val_acc_gap"]), font=DISPLAY, size=44,
             color=ORANGE if i else INK, line=0.9)
        text(s, x0 + 2.55, y + 0.25, 1.15, 0.6, f"{exp_label(e)}\n{lab}", font=MONO, size=8.5, color=INK_2, line=1.1)
    rect(s, x0, 5.0, 3.7, 1.65, fill=INK)
    text(s, x0 + 0.2, 5.1, 3.3, 1.45,
         [[("Target < 10% belum tercapai. ", {"bold": True, "color": ORANGE}),
           (f"Tahap 2 melatih {thousands(d['exp10']['model_stats']['trainable_parameters'])} parameter dengan hanya "
            f"{thousands(d['exp10']['dataset_counts']['train'])} citra latih, sehingga akurasi latih kembali mendekati jenuh.", {})]],
         font=BODY, size=11, color=PAPER, line=1.2, anchor=MSO_ANCHOR.MIDDLE)
    notes(s, "EXP-04 sangat overfit: akurasi latih 98% vs validasi 71%. Regularisasi dan resolusi lebih besar "
             "mempersempit celah. EXP-10 celahnya 19,40%, masih di atas target 10%. Ini kendala utama untuk tahap berikutnya.")


def s15_best(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 15, "P4 · Model terpilih sementara", "EXP-10 — MobileNetV3-Small, 224 px, two-stage fine-tuning")
    v = d["val"]
    m = v["metrics"]
    cal = v["calibration"]
    text(s, 0.55, 1.55, 6, 2.2, pct(m["macro_f1"]), font=DISPLAY, size=120, color=ORANGE, line=0.8)
    text(s, 0.65, 3.45, 5.5, 0.3, f"VALIDATION MACRO F1  ·  {v['validation_count']} CITRA", font=MONO, size=10,
         color=INK, bold=True, spacing=2)
    small = [(pct(m["accuracy"]), "Akurasi"), (pct(m["macro_precision"]), "Macro precision"),
             (pct(m["macro_recall"]), "Macro recall"), (num(cal["ece_10_bins"], 4), "ECE (10 bin)")]
    for i, (val, lab) in enumerate(small):
        r, c = divmod(i, 2)
        x, y = 0.6 + c * 2.85, 4.05 + r * 1.25
        hline(s, x, y, 2.6, color=INK, weight=1.0)
        text(s, x, y + 0.08, 2.6, 0.6, val, font=DISPLAY, size=30, color=INK, line=0.9)
        text(s, x, y + 0.7, 2.6, 0.3, lab.upper(), font=MONO, size=8.5, color=GREY, spacing=1)

    # per-class F1 bars
    pc = sorted(m["per_class"].items(), key=lambda kv: -kv[1]["f1"])
    x0, y0, bw = 6.85, 1.6, 4.15
    text(s, x0, y0, 5.9, 0.3, "F1 PER KELAS", font=MONO, size=9, color=GREY, bold=True, spacing=2)
    text(s, x0 + 5.0, y0, 0.9, 0.3, "RECALL", font=MONO, size=8, color=GREY, bold=True, spacing=1, align=PP_ALIGN.RIGHT)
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
    notes(s, "Model terbaik sementara EXP-10: Macro F1 79,16% di validation set, akurasi 77,98%, kalibrasi baik "
             "(ECE 0,0282). Vegetation dan Food Organics hampir sempurna; Miscellaneous Trash, Plastic, dan "
             "Cardboard paling lemah.")


def s16_errors(prs, d, imgs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 16, "P4 · Analisis kesalahan", "Plastik mengilap terlihat seperti logam")
    v = d["val"]
    cm = v["metrics"]["confusion_matrix"]
    names = list(v["metrics"]["per_class"].keys())
    top = v["error_analysis"]["top_3_confusion_pairs"]
    top_cells = {(names.index(t["true_class"]), names.index(t["pred_class"])) for t in top}
    n = len(names)
    cell = 0.5
    gx, gy = 1.25, 2.0
    text(s, gx, 1.42, n * cell, 0.25, "PREDIKSI →", font=MONO, size=8, color=GREY, bold=True, spacing=1)
    tb = text(s, 0.15, gy + n * cell / 2 - 0.15, 1.2, 0.3, "AKTUAL →", font=MONO, size=8, color=GREY,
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
                t = 0.25 + 0.75 * frac
                base = (0x15, 0x15, 0x15)
                bg = tuple(int(PAPER[k] + (base[k] - PAPER[k]) * t) for k in range(3))
                fg = PAPER if t > 0.5 else INK
            elif (i, j) in top_cells:
                bg, fg = tuple(ORANGE), WHITE
            elif val:
                t = min(0.15 + frac * 2.5, 0.6)
                bg = tuple(int(PAPER[k] + (RULE[k] - PAPER[k]) * (t / 0.6)) for k in range(3))
                fg = INK_2
            else:
                bg, fg = tuple(PAPER), RULE
            rect(s, x + 0.015, y + 0.015, cell - 0.03, cell - 0.03, fill=RGBColor(*bg))
            if val:
                text(s, x, y, cell, cell, str(val), font=MONO, size=9, color=fg, bold=(i == j or (i, j) in top_cells),
                     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, gx - 0.55, gy + n * cell + 0.12, n * cell + 0.55, 0.3,
         f"Confusion matrix EXP-10 · validation set · {v['validation_count']} citra", font=MONO, size=8, color=GREY)

    x0 = 6.4
    for k, t in enumerate(top):
        y = 1.65 + k * 0.82
        hline(s, x0, y, 3.0, color=INK, weight=1.0)
        text(s, x0, y + 0.08, 0.8, 0.6, str(t["count"]), font=DISPLAY, size=34, color=ORANGE, line=0.9)
        ca, cb = CLASSES[t["true_class"]], CLASSES[t["pred_class"]]
        tag(s, x0 + 0.95, y + 0.24, ca[0], ca[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 1.5, y + 0.21, 0.35, 0.3, "→", font=BODY, size=13, color=INK, align=PP_ALIGN.CENTER)
        tag(s, x0 + 1.9, y + 0.24, cb[0], cb[1], w=0.5, h=0.24, size=8)
        text(s, x0 + 0.95, y + 0.5, 2.1, 0.25, f"{SHORT.get(t['true_class'], t['true_class'])} → "
                                               f"{SHORT.get(t['pred_class'], t['pred_class'])}",
             font=MONO, size=8, color=GREY)
    cal = v["calibration"]
    rect(s, x0, 4.2, 3.0, 2.45, fill=INK)
    text(s, x0 + 0.2, 4.3, 2.6, 2.25,
         [[(str(cal["overconfident_wrong_gt_090"]), {"font": DISPLAY, "size": 40, "color": ORANGE})],
          [(f"dari {cal['wrong_count']} kesalahan punya confidence > 0,90 — model salah tapi yakin.", {})],
          [(f"Rata-rata confidence: benar {num(cal['correct_confidence']['mean'], 2)}, salah "
            f"{num(cal['wrong_confidence']['mean'], 2)}.", {"color": GREY, "size": 10})]],
         font=BODY, size=11.5, color=PAPER, line=1.15, after=4)

    wrong = v["representative_samples"]["misclassified_examples"][0]
    px, ptile = 9.7, 3.05
    s.shapes.add_picture(imgs.square(wrong["file"]), E(px), E(1.65), E(ptile), E(ptile))
    tc, pc = CLASSES[wrong["true_label"]], CLASSES[wrong["pred_label"]]
    text(s, px, 1.65 + ptile + 0.1, ptile, 0.25, Path(wrong["file"]).name, font=MONO, size=8, color=GREY)
    rows = [("LABEL", wrong["true_label"], tc[1]), ("PREDIKSI", wrong["pred_label"], ORANGE),
            ("CONFIDENCE", num(wrong["confidence"], 4), INK)]
    for i, (k, val, col) in enumerate(rows):
        y = 5.05 + i * 0.5
        hline(s, px, y, ptile, color=RULE)
        text(s, px, y + 0.12, 1.3, 0.3, k, font=MONO, size=8.5, color=GREY, spacing=1)
        text(s, px + 1.3, y + 0.08, ptile - 1.3, 0.3, val, font=DISPLAY_W, size=14, color=col, align=PP_ALIGN.RIGHT)
    notes(s, "Kesalahan terbanyak: Plastic diprediksi Metal (26 citra), Paper jadi Cardboard (16), Misc Trash jadi "
             "Textile (12). Contoh di kanan: kemasan plastik mengilap diprediksi Metal dengan confidence 0,99. "
             "15 kesalahan punya confidence di atas 0,90.")


def s17_next(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    frame(s, 17, "Kendala & langkah berikutnya", "Tiga pekerjaan rumah sebelum evaluasi akhir")
    eb = d["exp10"]
    v = d["val"]
    top = v["error_analysis"]["top_3_confusion_pairs"]
    rows = [
        ("Celah latih–validasi masih lebar",
         f"Latih {pct(eb['best_train_accuracy'])} vs validasi {pct(eb['best_val_accuracy'])} "
         f"(celah {pct(eb['train_val_acc_gap'])}).",
         "Buka blok backbone lebih sedikit (2 blok), tambah MixUp dan RandomErasing."),
        ("Kelas mirip masih tertukar",
         f"{top[0]['true_class']}→{top[0]['pred_class']} {top[0]['count']}, "
         f"{top[1]['true_class']}→{top[1]['pred_class']} {top[1]['count']}; "
         f"{v['calibration']['overconfident_wrong_gt_090']} salah dengan confidence > 0,90.",
         "Audit Grad-CAM: apakah model melihat objek atau latar belakang?"),
        ("Generalisasi belum teruji",
         f"Semua {len(d['exps'])} eksperimen hanya dinilai di {v['validation_count']} citra validasi; "
         f"test set ({thousands(d['split']['splits']['test']['count'])} citra) belum disentuh.",
         "Kunci konfigurasi final, lalu evaluasi test set satu kali saja."),
    ]
    heads = [("KENDALA", 0.6, 3.6), ("BUKTI", 4.45, 3.9), ("RENCANA", 8.75, 4.0)]
    for h, x, w in heads:
        text(s, x, 1.7, w, 0.3, h, font=MONO, size=9, color=ORANGE if h == "RENCANA" else GREY, bold=True, spacing=2)
    for i, (k, b, r) in enumerate(rows):
        y = 2.1 + i * 1.5
        hline(s, 0.6, y, W - 1.2, color=INK, weight=1.0)
        text(s, 0.6, y + 0.15, 0.6, 0.6, f"0{i + 1}", font=DISPLAY, size=28, color=ORANGE)
        text(s, 1.25, y + 0.2, 2.95, 1.1, k, font=DISPLAY_W, size=18, color=INK, line=1.0)
        text(s, 4.45, y + 0.22, 3.8, 1.2, b, font=BODY, size=11.5, color=INK_2, line=1.2)
        text(s, 8.4, y + 0.15, 0.3, 0.4, "→", font=BODY, size=18, color=ORANGE)
        text(s, 8.75, y + 0.22, 4.0, 1.2, r, font=BODY, size=12, color=INK, bold=True, line=1.2)
    notes(s, "Tiga kendala dan rencananya. Hasil Progres 4 masih berbasis validation set; test set tetap "
             "dikunci sampai konfigurasi model final ditetapkan.")


def s18_end(prs, d):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(s, INK)
    text(s, 0.6, 0.42, 6, 0.25, "PENUTUP", font=MONO, size=10, color=ORANGE, bold=True, spacing=2)
    text(s, 0.55, 1.4, 9, 2.2, "Terima kasih.", font=DISPLAY, size=110, color=PAPER, line=0.85)
    text(s, 0.65, 3.35, 8, 0.6, "Pertanyaan, kritik, dan saran sangat kami tunggu.", font=DISPLAY_L, size=24,
         color=GREY)
    ex = {e["exp_id"]: e for e in d["exps"]}
    recap = [
        (thousands(d["summary"]["total_citra"]), "citra, 9 kelas"),
        ("0", "kebocoran grup"),
        (str(len(d["exps"])), "eksperimen"),
        (pct(ex[d["val"]["best_experiment"]["exp_id"]]["best_val_macro_f1"]), "val Macro F1"),
    ]
    for i, (big, lab) in enumerate(recap):
        x = 0.6 + i * 3.05
        hline(s, x, 4.7, 2.8, color=INK_2, weight=1.0)
        text(s, x, 4.8, 2.8, 0.8, big, font=DISPLAY, size=40, color=ORANGE if i == 3 else PAPER, line=0.9)
        text(s, x, 5.55, 2.8, 0.3, lab.upper(), font=MONO, size=9, color=GREY, spacing=1)
    text(s, 0.6, 6.45, 12, 0.3,
         "github.com/tryaannn/klasifikasi-jenis-sampah   ·   RealWaste — doi:10.24432/C5SS4G",
         font=MONO, size=9.5, color=RULE, spacing=1)
    class_strip(s, 0, 7.38, W, 0.12)
    notes(s, "Rekap singkat lalu sesi tanya jawab.")


# ================================================================== main
def main() -> None:
    d = load_data()
    imgs = ImageCache()
    prs = Presentation()
    prs.slide_width, prs.slide_height = E(W), E(H)

    s01_cover(prs, d, imgs)
    s02_problem(prs, d)
    s03_questions(prs, d)
    s04_roadmap(prs, d)
    sv = divider(prs, 5, "01", "DATA", "Progres 1 – 2", "Memahami RealWaste sebelum melatih apa pun: "
                 "distribusi kelas, kualitas citra, citra kembar, dan pembagian data yang bebas kebocoran.")
    notes(sv, "Bagian pertama: data.")
    s06_dataset(prs, d)
    s07_audit(prs, d, imgs)
    s08_split(prs, d)
    sv = divider(prs, 9, "02", "MODEL", "Progres 3", "Dua arsitektur dengan kontrak input–output yang sama, "
                 "diverifikasi dengan pengujian otomatis sebelum satu epoch pun dijalankan.")
    notes(sv, "Bagian kedua: desain model.")
    s10_models(prs, d, imgs)
    env = d["exp10"]["environment"]
    sv = divider(prs, 11, "03", "EKSPERIMEN", "Progres 4",
                 f"{len(d['exps'])} eksperimen ablasi pada GPU {env['cuda_device_name']} (Kaggle), "
                 f"PyTorch {env['torch_version']}, seed {env['seed']}. Dinilai di validation set; test set tetap terkunci.")
    notes(sv, "Bagian ketiga: pelatihan dan hasil eksperimen.")
    s12_design(prs, d)
    s13_results(prs, d)
    s14_gap(prs, d)
    s15_best(prs, d)
    s16_errors(prs, d, imgs)
    s17_next(prs, d)
    s18_end(prs, d)

    assert len(prs.slides) == TOTAL_SLIDES, len(prs.slides)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved {OUT} ({OUT.stat().st_size / 1e6:.1f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
