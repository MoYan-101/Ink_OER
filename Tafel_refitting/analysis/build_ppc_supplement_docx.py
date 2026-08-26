#!/usr/bin/env python3
"""Build the 97-page supplementary PPC figure atlas as a DOCX file."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor


EXPECTED_RECORDS = 97


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _normalized_doi(row: dict[str, str]) -> str:
    doi = (row.get("doi") or "").strip() or (row.get("workbook_doi") or "").strip()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    return doi.lower()


def _set_font(style, name: str, size_pt: float, bold: bool = False) -> None:
    style.font.name = name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    r_pr = style.element.get_or_add_rPr()
    r_fonts = r_pr.get_or_add_rFonts()
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        r_fonts.set(qn(f"w:{attr}"), name)


def _configure_styles(document: Document) -> None:
    styles = document.styles

    normal = styles["Normal"]
    _set_font(normal, "Arial", 11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    heading_specs = {
        "Heading 1": (16, 18, 10),
        "Heading 2": (13, 14, 7),
        "Heading 3": (12, 10, 5),
    }
    for name, (size, before, after) in heading_specs.items():
        style = styles[name]
        _set_font(style, "Arial", size, bold=True)
        style.font.color.rgb = RGBColor(46, 116, 181)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    try:
        figure_caption = styles["FigureCaption"]
    except KeyError:
        figure_caption = styles.add_style("FigureCaption", WD_STYLE_TYPE.PARAGRAPH)
    figure_caption.base_style = normal
    _set_font(figure_caption, "Arial", 10)
    figure_caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    figure_caption.paragraph_format.space_before = Pt(6)
    figure_caption.paragraph_format.space_after = Pt(0)
    figure_caption.paragraph_format.line_spacing = Pt(12)
    figure_caption.paragraph_format.keep_together = True
    figure_caption.paragraph_format.widow_control = False


def _configure_page(document: Document) -> None:
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width = Mm(297)
    section.page_height = Mm(210)
    section.left_margin = Mm(16.5)
    section.right_margin = Mm(16.5)
    section.top_margin = Mm(20)
    section.bottom_margin = Mm(20)
    section.header_distance = Mm(8)
    section.footer_distance = Mm(8)


def _preserve_images(document: Document) -> None:
    settings = document.settings.element
    if settings.find(qn("w:doNotCompressPictures")) is None:
        settings.append(OxmlElement("w:doNotCompressPictures"))
    if settings.find(qn("w14:defaultImageDpi")) is None:
        default_dpi = OxmlElement("w14:defaultImageDpi")
        default_dpi.set(qn("w14:val"), "300")
        settings.append(default_dpi)


def _load_records(selection_csv: Path, manifest_csv: Path, image_dir: Path) -> list[dict[str, object]]:
    selection = _read_csv(selection_csv)
    manifest_rows = _read_csv(manifest_csv)
    manifest_by_record: dict[int, dict[str, str]] = {}
    for row in manifest_rows:
        record = int(row["sample_record"])
        if record in manifest_by_record:
            raise ValueError(f"Duplicate sample_record in curve manifest: {record}")
        manifest_by_record[record] = row

    selected_records = [int(row["sample_record"]) for row in selection]
    expected = list(range(1, EXPECTED_RECORDS + 1))
    if selected_records != expected:
        raise ValueError("PPC selection must contain sample_record 1..97 in ascending order")

    records: list[dict[str, object]] = []
    for selected in selection:
        record = int(selected["sample_record"])
        manifest = manifest_by_record.get(record)
        if manifest is None:
            raise ValueError(f"Missing curve-manifest row for Record {record:03d}")
        curve_id = selected["curve_id"].strip()
        if curve_id != manifest["curve_id"].strip():
            raise ValueError(
                f"Record {record:03d} curve mismatch: selection={curve_id}, "
                f"manifest={manifest['curve_id']}"
            )
        doi = _normalized_doi(manifest)
        if not doi:
            raise ValueError(f"Missing DOI for Record {record:03d}")
        image_path = image_dir / selected["ppc_image"].strip()
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        records.append(
            {
                "record": record,
                "curve_id": curve_id,
                "doi": doi,
                "image_path": image_path,
            }
        )

    image_inventory = sorted(image_dir.glob("record_*__bayesian_local_line_regional_ppc.png"))
    if len(image_inventory) != EXPECTED_RECORDS:
        raise ValueError(f"Expected 97 PPC PNGs, found {len(image_inventory)}")
    return records


def _caption_text(index: int, record: int, curve_id: str, doi: str) -> str:
    return (
        f"Figure S{index}. Record {record:03d} (curve {curve_id}; DOI: {doi}). "
        "(a) Digitized LSV data. "
        "(b) Bayesian Student-t local-line fit in the selected Tafel region."
    )


def _add_figure_page(document: Document, item: dict[str, object], index: int) -> str:
    record = int(item["record"])
    curve_id = str(item["curve_id"])
    doi = str(item["doi"])
    image_path = Path(item["image_path"])

    picture_paragraph = document.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_paragraph.paragraph_format.space_before = Pt(0)
    picture_paragraph.paragraph_format.space_after = Pt(0)
    picture_paragraph.paragraph_format.keep_with_next = True
    picture_paragraph.paragraph_format.widow_control = False
    if index > 1:
        picture_paragraph.paragraph_format.page_break_before = True

    run = picture_paragraph.add_run()
    shape = run.add_picture(str(image_path), width=Mm(260))
    alt_text = (
        f"Figure S{index}, Record {record:03d}: two-panel digitized polarization "
        "data and Bayesian local-line Tafel fit."
    )
    shape._inline.docPr.set("name", f"Figure S{index}")
    shape._inline.docPr.set("title", f"Figure S{index}")
    shape._inline.docPr.set("descr", alt_text)

    caption = document.add_paragraph(style="FigureCaption")
    caption.paragraph_format.keep_together = True
    caption.paragraph_format.widow_control = False
    caption_text = _caption_text(index, record, curve_id, doi)
    label = f"Figure S{index}."
    label_run = caption.add_run(label)
    label_run.bold = True
    caption.add_run(caption_text[len(label) :])
    return caption_text


def _verify_package(output_path: Path, expected_captions: list[str]) -> None:
    with ZipFile(output_path) as archive:
        document_xml = archive.read("word/document.xml").decode("utf-8")
        rels_xml = archive.read("word/_rels/document.xml.rels").decode("utf-8")

    drawing_count = document_xml.count("<w:drawing>")
    caption_style_count = document_xml.count('w:val="FigureCaption"')
    page_break_count = document_xml.count("<w:pageBreakBefore")
    image_rel_count = len(re.findall(r'Target="media/image\d+\.png"', rels_xml))
    if drawing_count != EXPECTED_RECORDS:
        raise RuntimeError(f"Expected 97 drawings, found {drawing_count}")
    if caption_style_count != EXPECTED_RECORDS:
        raise RuntimeError(f"Expected 97 FigureCaption paragraphs, found {caption_style_count}")
    if page_break_count != EXPECTED_RECORDS - 1:
        raise RuntimeError(f"Expected 96 page breaks, found {page_break_count}")
    if image_rel_count != EXPECTED_RECORDS:
        raise RuntimeError(f"Expected 97 embedded PNG relationships, found {image_rel_count}")

    reopened = Document(output_path)
    actual_captions = [
        paragraph.text
        for paragraph in reopened.paragraphs
        if paragraph.style.name == "FigureCaption"
    ]
    if actual_captions != expected_captions:
        raise RuntimeError("Caption text/order differs from the validated 97-record mapping")


def build_document(selection_csv: Path, manifest_csv: Path, image_dir: Path, output_path: Path) -> None:
    records = _load_records(selection_csv, manifest_csv, image_dir)
    document = Document()
    _configure_page(document)
    _configure_styles(document)
    _preserve_images(document)

    properties = document.core_properties
    properties.title = "Supplementary PPC Figures S1-S97"
    properties.subject = "Digitized LSV data and Bayesian local-line Tafel fits"
    properties.keywords = "Tafel, posterior predictive check, supplementary figures"
    properties.author = ""
    properties.last_modified_by = ""

    captions = [
        _add_figure_page(document, item, index)
        for index, item in enumerate(records, start=1)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    _verify_package(output_path, captions)
    print(f"Wrote {output_path}")
    print(f"Figures: {len(records)}; captions with DOI: {sum('DOI:' in c for c in captions)}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-csv",
        type=Path,
        default=project_root / "RESULTS/01_PPC_REVIEW/PPC_SELECTION.csv",
    )
    parser.add_argument(
        "--manifest-csv",
        type=Path,
        default=project_root / "RESULTS/02_TAFEL_CURVE_QC/curve_manifest.csv",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=project_root / "RESULTS/07_PPC_DISPLAY_20260825",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root
        / "RESULTS/07_PPC_DISPLAY_20260825/PPC_two_panel_figures_S1-S97.docx",
    )
    args = parser.parse_args()
    build_document(args.selection_csv, args.manifest_csv, args.image_dir, args.output)


if __name__ == "__main__":
    main()
