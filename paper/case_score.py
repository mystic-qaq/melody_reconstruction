"""Engrave the aligned excerpts from media/score_example for the report."""

from pathlib import Path
import xml.etree.ElementTree as ET

import pymupdf
import verovio

ROOT = Path(__file__).resolve().parent
SCORES = ROOT.parent / "media" / "score_example"
SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")


def engrave(toolkit, path: Path) -> bytes:
    score = ET.parse(path)
    score.find("./part-list/score-part/part-name").text = ""
    for measure in score.findall("./part/measure"):
        for direction in measure.findall("direction"):
            measure.remove(direction)
    if not toolkit.loadData(ET.tostring(score.getroot(), encoding="unicode")):
        raise ValueError(f"Could not engrave {path}")
    if toolkit.getPageCount() != 1:
        raise ValueError(f"Expected a single system for {path}")
    svg = ET.fromstring(toolkit.renderToSVG(1))
    # Verovio scales the engraving with a nested SVG. Move its viewBox to the
    # root so the PDF renderer applies the same scaling to all glyphs.
    drawing = svg.find(f"{{{SVG}}}svg")
    svg.set("viewBox", drawing.attrib.pop("viewBox"))
    drawing.tag = f"{{{SVG}}}g"
    for parent in drawing.iter():
        for node in list(parent):
            if "placeholder" in node.get("class", "").split():
                parent.remove(node)
            elif "stroke-width" in node.attrib and "stroke" not in node.attrib:
                node.set("stroke", "#333333")
    with pymupdf.open("svg", ET.tostring(svg)) as layout:
        return layout.convert_to_pdf()


def main() -> None:
    toolkit = verovio.toolkit()
    toolkit.setOptions({"adjustPageHeight": True, "breaks": "none", "header": "none",
                        "footer": "none", "pageWidth": 1600, "scale": 36,
                        "pageMarginTop": 10, "pageMarginBottom": 10,
                        "pageMarginLeft": 20, "pageMarginRight": 20})
    with pymupdf.open() as figure:
        page = figure.new_page(width=600, height=413)
        ink = (0.12, 0.21, 0.31)
        rule = (0.82, 0.86, 0.91)
        page.insert_text((16, 16), "原曲  ·  前两小节", fontname="china-s", fontsize=12, color=ink)
        with pymupdf.open("pdf", engrave(toolkit, SCORES / "reference.musicxml")) as score:
            page.show_pdf_page(pymupdf.Rect(160, 10, 438, 73), score, 0)
        page.insert_text((69, 92), "受扰输入", fontname="china-s", fontsize=12, color=ink)
        page.insert_text((340, 92), "模型 P 重建", fontname="china-s", fontsize=12, color=ink)
        for index, level in enumerate((8, 16, 24, 32)):
            top = 99 + index * 78
            page.draw_line((14, top), (586, top), color=rule, width=0.6)
            page.insert_text((16, top + 39), f"t = {level}", fontsize=11, color=ink)
            for left, side in ((61, "input"), (332, "output")):
                path = SCORES / f"t{level:02d}_{side}.musicxml"
                with pymupdf.open("pdf", engrave(toolkit, path)) as score:
                    page.show_pdf_page(pymupdf.Rect(left, top + 3, left + 253, top + 74), score, 0)
        figure.save(ROOT / "figures" / "score_example.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    main()
