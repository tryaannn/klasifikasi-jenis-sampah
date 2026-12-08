"""Sync the compact Progres 5 deck with BAB V of the report, in place.

`output/DL_A_KelompokART_Presentasi_Progres5_Ringkas.pptx` carries manual font
edits that a rebuild with build_progress5_slides.py would lose, so this script
edits only the text of the conclusion slide and adds the Kaggle notebook links to
the closing slide. Formatting of every existing run is kept.

Safe to run more than once.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_progress5_slides as p5  # noqa: E402
from pptx import Presentation  # noqa: E402

DECK = p5.OUT_COMPACT
EMU = 914400


def _col(slide, left: float) -> list:
    shapes = [sh for sh in slide.shapes if sh.has_text_frame and abs(sh.left / EMU - left) < 0.02
              and sh.text_frame.text.strip()]
    return sorted(shapes, key=lambda sh: sh.top)


def patch_conclusion(slide, d) -> None:
    items = p5.conclusion_items(d)
    bigs, labels, bodies = _col(slide, 1.3), _col(slide, 1.32), _col(slide, 7.55)
    assert len(bigs) == len(labels) == len(bodies) == len(items), (len(bigs), len(labels), len(bodies))
    for (big, lab, _head, body), sb, sl, sy in zip(items, bigs, labels, bodies):
        p5.set_text(sb, big)
        p5.set_text(sl, lab.upper())
        p5.set_text(sy, body)
    bar = p5.find_shape(slide, "SARAN")
    runs = [r for p in bar.text_frame.paragraphs for r in p.runs]
    runs[1].text = p5.SUGGESTION_BAR
    for r in runs[2:]:
        r.text = ""
    p5.notes(slide, p5.conclusion_notes(True))


def patch_closing(slide) -> None:
    if any(sh.has_text_frame and sh.text_frame.text.startswith("NOTEBOOK KAGGLE") for sh in slide.shapes):
        return
    p5.add_kaggle_links(slide)
    p5.notes(slide, "[±20 detik] " + p5.CLOSING_NOTES)


def main() -> None:
    d = p5.load()
    prs = Presentation(str(DECK))
    for sl in prs.slides:
        if sl.has_notes_slide and sl.notes_slide.notes_placeholder is not None:
            p5.pv._NOTES_TEMPLATE = sl.notes_slide.notes_placeholder._element
            break
    slides = list(prs.slides)
    assert len(slides) == 14, len(slides)
    concl = next(s for s in slides if any(sh.has_text_frame and sh.text_frame.text == "KESIMPULAN"
                                          for sh in s.shapes))
    patch_conclusion(concl, d)
    patch_closing(slides[-1])
    prs.save(str(DECK))
    print(f"Patched {DECK}")


if __name__ == "__main__":
    main()
