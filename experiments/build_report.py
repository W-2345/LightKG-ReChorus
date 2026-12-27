"""Build DOCX and PDF versions of the LightKG report from Markdown."""

from pathlib import Path
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE_REPORT = ROOT / "deliverables" / "report"
REPORT_DIR = DELIVERABLE_REPORT if DELIVERABLE_REPORT.exists() else ROOT / "report"
SOURCE = REPORT_DIR / "复现报告.md"
DOCX_OUT = REPORT_DIR / "复现报告.docx"
PDF_OUT = REPORT_DIR / "复现报告.pdf"


def clean_inline(text):
    return text.replace("`", "").strip()


def parse_markdown(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    blocks = []
    index = 0
    figure_number = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("<!--"):
            index += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            blocks.append(
                ("heading", len(heading.group(1)), clean_inline(heading.group(2)))
            )
            index += 1
            continue

        image = re.match(r"^!\[(.*?)\]\((.+?)\)$", line)
        if image:
            figure_number += 1
            image_path = (path.parent / image.group(2)).resolve()
            blocks.append(
                ("image", image_path, figure_number, image.group(1).strip())
            )
            index += 1
            continue

        if line.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = []
            for table_line in table_lines:
                cells = [clean_inline(cell) for cell in table_line.strip("|").split("|")]
                if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                    continue
                rows.append(cells)
            blocks.append(("table", rows))
            continue

        if re.match(r"^\d+\.\s+", line) or line.startswith("- "):
            items = []
            ordered = bool(re.match(r"^\d+\.\s+", line))
            while index < len(lines):
                current = lines[index].strip()
                pattern = r"^\d+\.\s+" if ordered else r"^-\s+"
                match = re.match(pattern, current)
                if not match:
                    break
                items.append(clean_inline(current[match.end():]))
                index += 1
            blocks.append(("list", ordered, items))
            continue

        paragraph_lines = [line]
        index += 1
        while index < len(lines):
            following = lines[index].strip()
            if (
                not following
                or following.startswith("#")
                or following.startswith("|")
                or following.startswith("![")
                or re.match(r"^\d+\.\s+", following)
                or following.startswith("- ")
                or following.startswith("<!--")
            ):
                break
            paragraph_lines.append(following)
            index += 1
        blocks.append(("paragraph", clean_inline(" ".join(paragraph_lines))))
    return blocks


def set_run_font(run, latin="Times New Roman", east_asia="SimSun", size=None, bold=None):
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_cell_border(cell, color="D9D9D9", size="4"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:color"), color)
        borders.append(element)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def build_docx(blocks):
    doc = Document()
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    for side in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, side, Inches(1))

    styles = doc.styles
    title_style = styles["Title"]
    title_style.font.name = "Times New Roman"
    title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    title_style.font.size = Pt(18)
    title_style.font.color.rgb = RGBColor(0, 0, 0)
    for border in title_style.element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")

    for name, size in (("Heading 1", 15), ("Heading 2", 13)):
        style = styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.keep_with_next = True

    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)

    add_page_number(section.footer.paragraphs[0])

    for block in blocks:
        kind = block[0]
        if kind == "heading":
            level, text = block[1], block[2]
            paragraph = doc.add_paragraph(style="Title" if level == 1 else f"Heading {level - 1}")
            if level == 1:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(text)
            set_run_font(
                run,
                east_asia="SimSun",
                size=18 if level == 1 else (15 if level == 2 else 13),
                bold=level > 1,
            )
        elif kind == "paragraph":
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Pt(24)
            run = paragraph.add_run(block[1])
            set_run_font(run)
        elif kind == "list":
            _, ordered, items = block
            style = "List Number" if ordered else "List Bullet"
            for item in items:
                paragraph = doc.add_paragraph(style=style)
                run = paragraph.add_run(item)
                set_run_font(run)
        elif kind == "image":
            _, image_path, figure_number, caption = block
            if not image_path.exists():
                raise FileNotFoundError(image_path)
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.add_run().add_picture(str(image_path), width=Inches(6.35))
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.paragraph_format.keep_with_next = False
            cap_run = cap.add_run(f"图 {figure_number}  {caption}")
            set_run_font(cap_run, size=10)
        elif kind == "table":
            rows = block[1]
            table = doc.add_table(rows=len(rows), cols=len(rows[0]))
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            table.autofit = True
            for r_index, row in enumerate(rows):
                for c_index, value in enumerate(row):
                    cell = table.cell(r_index, c_index)
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    set_cell_border(cell)
                    cell.text = ""
                    run = cell.paragraphs[0].add_run(value)
                    set_run_font(
                        run,
                        size=9.5,
                        bold=(r_index == 0),
                    )
                    if r_index == 0:
                        set_cell_shading(cell, "1F4E79")
                        run.font.color.rgb = RGBColor(255, 255, 255)
                    elif r_index % 2 == 0:
                        set_cell_shading(cell, "F2F2F2")
            doc.add_paragraph()

    doc.core_properties.title = "基于 ReChorus 的 LightKG 知识图谱推荐算法复现报告"
    doc.core_properties.subject = "课程论文复现"
    doc.save(DOCX_OUT)


def fit_image(image_path, max_width, max_height):
    with PILImage.open(image_path) as image:
        width_px, height_px = image.size
    ratio = min(
        max_width / width_px,
        max_height / height_px,
    )
    return width_px * ratio, height_px * ratio


def pdf_paragraph(text, style):
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    return Paragraph(text, style)


def build_pdf(blocks):
    pdfmetrics.registerFont(
        TTFont("CJKBody", r"C:\Windows\Fonts\simsun.ttc", subfontIndex=0)
    )
    pdfmetrics.registerFont(
        TTFont("CJKHead", r"C:\Windows\Fonts\msyhbd.ttc", subfontIndex=0)
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            fontName="CJKHead",
            fontSize=17,
            leading=23,
            textColor=colors.black,
            alignment=TA_CENTER,
            spaceAfter=12,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="H1CN",
            parent=styles["Heading1"],
            fontName="CJKHead",
            fontSize=14,
            leading=20,
            textColor=colors.black,
            spaceBefore=10,
            spaceAfter=6,
            keepWithNext=True,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="H2CN",
            parent=styles["Heading2"],
            fontName="CJKHead",
            fontSize=12,
            leading=18,
            textColor=colors.black,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="BodyCN",
            parent=styles["BodyText"],
            fontName="CJKBody",
            fontSize=10.5,
            leading=16.5,
            firstLineIndent=21,
            spaceAfter=5,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="CaptionCN",
            parent=styles["BodyText"],
            fontName="CJKBody",
            fontSize=9,
            leading=12,
            alignment=TA_CENTER,
            spaceAfter=8,
            wordWrap="CJK",
        )
    )
    styles.add(
        ParagraphStyle(
            name="CellCN",
            parent=styles["BodyText"],
            fontName="CJKBody",
            fontSize=8.2,
            leading=10.5,
            wordWrap="CJK",
        )
    )

    story = []
    for block in blocks:
        kind = block[0]
        if kind == "heading":
            level, text = block[1], block[2]
            if level == 1:
                story.append(pdf_paragraph(text, styles["ReportTitle"]))
            elif level == 2:
                story.append(pdf_paragraph(text, styles["H1CN"]))
            else:
                story.append(pdf_paragraph(text, styles["H2CN"]))
        elif kind == "paragraph":
            story.append(pdf_paragraph(block[1], styles["BodyCN"]))
        elif kind == "list":
            _, ordered, items = block
            for number, item in enumerate(items, start=1):
                prefix = f"{number}. " if ordered else "• "
                story.append(pdf_paragraph(prefix + item, styles["BodyCN"]))
        elif kind == "image":
            _, image_path, figure_number, caption = block
            width_px, height_px = fit_image(
                image_path,
                max_width=6.35 * inch,
                max_height=3.9 * inch,
            )
            image = RLImage(str(image_path), width=width_px, height=height_px)
            image.hAlign = "CENTER"
            story.append(image)
            story.append(
                pdf_paragraph(f"图 {figure_number}  {caption}", styles["CaptionCN"])
            )
        elif kind == "table":
            rows = block[1]
            data = [
                [pdf_paragraph(cell, styles["CellCN"]) for cell in row]
                for row in rows
            ]
            column_count = len(rows[0])
            col_width = 6.35 * inch / column_count
            table = Table(
                data,
                colWidths=[col_width] * column_count,
                repeatRows=1,
                hAlign="CENTER",
            )
            table_cmds = [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D9D9D9")),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
            for row_index in range(2, len(rows), 2):
                table_cmds.append(
                    ("BACKGROUND", (0, row_index), (-1, row_index), colors.HexColor("#F2F2F2"))
                )
            table.setStyle(TableStyle(table_cmds))
            story.append(table)
            story.append(Spacer(1, 6))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("CJKBody", 9)
        canvas.drawCentredString(letter[0] / 2, 0.45 * inch, str(doc.page))
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=inch,
        rightMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
        title="基于 ReChorus 的 LightKG 知识图谱推荐算法复现报告",
        author="LightKG Reproduction Team",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    blocks = parse_markdown(SOURCE)
    build_docx(blocks)
    build_pdf(blocks)
    print(DOCX_OUT)
    print(PDF_OUT)


if __name__ == "__main__":
    main()
