# Report stage: one report record rendered to Markdown and PDF.
#
# build_report combines the collected sources and the analysis result into a
# single Report object. The same object drives the Streamlit screen and both
# downloads, so all three always show identical content. The report contains:
#   - the topic and retrieval date,
#   - the executive summary and main findings,
#   - key extracted statements grouped by source,
#   - important keywords and recurring topics,
#   - the source comparison table and potential differences, shown side by
#     side under "Potential differences - review in context",
#   - limitations, including every page that could not be used and why,
#   - a numbered list of original source URLs.
#
# Every statement, including both sides of a flagged difference, is followed
# by a clickable source ID such as [S1]. Webpage text is escaped before it is
# placed into Markdown or ReportLab markup, so page content cannot break the
# layout. The PDF is laid out with ReportLab, which handles text wrapping,
# long URLs, pagination, page numbers and clickable links.
#
# Usage:
#     from research.report import build_report, render_markdown, render_pdf
#     report = build_report(collection, analysis_result)
#     markdown_text = render_markdown(report)
#     pdf_bytes = render_pdf(report)
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from xml.sax.saxutils import escape as escape_xml

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from .analysis import AnalysisResult, Sentence
from .sources import SourceCollection

BASE_LIMITATIONS = [
    "Statements are extracted verbatim from web pages; they are not "
    "fact-checked or verified.",
    "Relevance uses keyword statistics (TF-IDF, BM25, TextRank), which can "
    "miss paraphrased or nuanced content and cannot judge source quality.",
    "The difference check is a simple numeric heuristic: it can miss real "
    "disagreements or flag compatible claims. A lack of flags does not mean "
    "the sources agree.",
    "Up to five usable static English HTML pages from a single search were "
    "read; PDFs, login walls, and JavaScript-only pages are skipped.",
    "Web pages and search results change over time; re-running the same "
    "topic may give different results.",
]
REPORT_NOTICE = "All statements are quoted verbatim from the cited pages."
DIFFERENCES_INTRO = (
    "These pairs mention the same phrase, unit, and year but give different "
    "values. They may still be compatible (different places, methods, or "
    "definitions)."
)
NO_DIFFERENCES = (
    "No numeric differences were flagged. This does not mean the sources "
    "agree."
)
SINGLE_SOURCE = (
    "Comparison requires at least two usable sources; only one was found."
)
NO_SUMMARY = "No topic-relevant statements were found in the retrieved pages."
NO_FINDINGS = "No additional distinct findings were found."
NO_STATEMENT = "No topic-relevant statement found."
NO_RECURRING = "None (a phrase must appear on at least two pages)."
MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>|#~$])")
COMPARISON_WIDTHS = (0.09, 0.2, 0.07, 0.2, 0.44)


@dataclass(frozen=True)
class SourceReference:
    """Store the numbered citation data for one source."""

    number: int
    source_id: str
    title: str
    url: str
    retrieved_at: str


@dataclass(frozen=True)
class Statement:
    """Store one verbatim statement and the ID of its source."""

    text: str
    source_id: str


@dataclass(frozen=True)
class DifferenceReference:
    """Store one flagged pair of statements for the report."""

    phrase: str
    unit: str
    period: str
    left: Statement
    right: Statement


@dataclass
class Report:
    """Hold every report section shared by the screen and both exports."""

    topic: str
    retrieved_at: str
    topic_matched: bool
    sources: list[SourceReference]
    summary: list[Statement]
    findings: list[Statement]
    statements_by_source: list[tuple[str, list[Statement]]]
    keywords: list[str]
    recurring: list[tuple[str, list[str]]]
    comparison_rows: list[dict]
    differences: list[DifferenceReference]
    limitations: list[str] = field(default_factory=list)

    def find_source(self, source_id: str) -> SourceReference:
        """Find the source reference for a source ID.

        Args:
            source_id: Stable source ID such as ``S1``.

        Returns:
            The matching source reference.
        """
        return next(
            source for source in self.sources if source.source_id == source_id
        )

    def build_file_stem(self) -> str:
        """Build a filesystem-safe download name from the topic.

        Returns:
            A name such as ``research-urban-trees``.
        """
        slug = re.sub(r"[^a-z0-9]+", "-", self.topic.lower()).strip("-")
        return f"research-{slug[:60] or 'report'}"


def convert_sentence(sentence: Sentence) -> Statement:
    """Convert an analysis sentence into a report statement.

    Args:
        sentence: Selected sentence.

    Returns:
        The statement with its source ID.
    """
    return Statement(sentence.text, sentence.source_id)


def build_report(
    collection: SourceCollection, analysis_result: AnalysisResult,
) -> Report:
    """Build the single report record used for the screen and exports.

    Args:
        collection: Collected sources and per-URL outcomes.
        analysis_result: Analysis of the collected sources.

    Returns:
        The report record.

    Raises:
        ValueError: If there are no usable sources.
    """
    if not collection.sources:
        raise ValueError("A report needs at least one usable source.")
    references = [
        SourceReference(
            number, source.source_id, source.title, source.url,
            source.retrieved_at,
        )
        for number, source in enumerate(collection.sources, start=1)
    ]
    statements_by_source = [
        (
            source_rank.source_id,
            [
                convert_sentence(sentence)
                for sentence in analysis_result.statements_by_source.get(
                    source_rank.source_id, []
                )
            ],
        )
        for source_rank in analysis_result.ranks
    ]
    limitations = [*BASE_LIMITATIONS, *analysis_result.notes]
    limitations.extend(
        f"Not used: {outcome.url} - {outcome.reason}"
        for outcome in collection.outcomes
        if outcome.status in ("failed", "skipped")
    )
    differences = [
        DifferenceReference(
            difference.phrase, difference.unit, difference.period,
            convert_sentence(difference.left),
            convert_sentence(difference.right),
        )
        for difference in analysis_result.differences
    ]
    return Report(
        topic=collection.topic,
        retrieved_at=min(
            source.retrieved_at for source in collection.sources
        ),
        topic_matched=analysis_result.topic_matched,
        sources=references,
        summary=[
            convert_sentence(sentence) for sentence in analysis_result.summary
        ],
        findings=[
            convert_sentence(sentence)
            for sentence in analysis_result.findings
        ],
        statements_by_source=statements_by_source,
        keywords=[keyword.term for keyword in analysis_result.keywords],
        recurring=[
            (keyword.term, list(keyword.source_ids))
            for keyword in analysis_result.recurring
        ],
        comparison_rows=analysis_result.df_comparison.to_dict("records"),
        differences=differences,
        limitations=limitations,
    )


def escape_markdown(text: str) -> str:
    """Escape webpage text so it renders literally in Markdown.

    Args:
        text: Untrusted text.

    Returns:
        Single-line text with Markdown control characters escaped.
    """
    single_line = re.sub(r"\s+", " ", str(text)).strip()
    return MARKDOWN_SPECIAL.sub(r"\\\1", single_line)


def encode_markdown_url(url: str) -> str:
    """Percent-encode characters that would break a Markdown link target.

    Args:
        url: Original URL.

    Returns:
        The URL safe to place inside ``(...)``.
    """
    return url.replace(" ", "%20").replace("(", "%28").replace(")", "%29")


def format_markdown_citation(report: Report, source_id: str) -> str:
    """Format a clickable ``[S1]`` citation in Markdown.

    Args:
        report: Report holding the source references.
        source_id: Source ID to cite.

    Returns:
        The Markdown link.
    """
    url = encode_markdown_url(report.find_source(source_id).url)
    return f"[\\[{source_id}\\]]({url})"


def format_markdown_statement(report: Report, statement: Statement) -> str:
    """Format an escaped statement followed by its citation.

    Args:
        report: Report holding the source references.
        statement: Statement to format.

    Returns:
        The Markdown text.
    """
    citation = format_markdown_citation(report, statement.source_id)
    return f"{escape_markdown(statement.text)} {citation}"


def build_markdown_evidence(report: Report) -> list[str]:
    """Build the summary, findings, and per-source Markdown sections.

    Args:
        report: Report to render.

    Returns:
        Markdown lines.
    """
    markdown_lines = ["## Executive summary", ""]
    markdown_lines += [
        f"- {format_markdown_statement(report, statement)}"
        for statement in report.summary
    ] or [NO_SUMMARY]
    markdown_lines += ["", "## Main findings", ""]
    markdown_lines += [
        f"{number}. {format_markdown_statement(report, statement)}"
        for number, statement in enumerate(report.findings, start=1)
    ] or [NO_FINDINGS]
    markdown_lines += ["", "## Key extracted statements by source", ""]
    for source_id, statements in report.statements_by_source:
        title = escape_markdown(report.find_source(source_id).title)
        markdown_lines += [f"### {source_id}: {title}", ""]
        markdown_lines += [
            f"- {format_markdown_statement(report, statement)}"
            for statement in statements
        ] or [f"- {NO_STATEMENT}"]
        markdown_lines.append("")
    return markdown_lines


def build_markdown_keywords(report: Report) -> list[str]:
    """Build the keywords and recurring topics Markdown section.

    Args:
        report: Report to render.

    Returns:
        Markdown lines.
    """
    keywords = ", ".join(escape_markdown(term) for term in report.keywords)
    recurring = "; ".join(
        f"{escape_markdown(term)} ("
        + ", ".join(
            format_markdown_citation(report, source_id)
            for source_id in source_ids
        )
        + ")"
        for term, source_ids in report.recurring
    )
    return [
        "## Important keywords and recurring topics", "",
        f"**Keywords:** {keywords or 'None found'}", "",
        f"**Recurring across pages:** {recurring or NO_RECURRING}",
    ]


def build_markdown_comparison(report: Report) -> list[str]:
    """Build the source comparison and potential differences sections.

    Args:
        report: Report to render.

    Returns:
        Markdown lines.
    """
    markdown_lines = [
        "", "## Source comparison", "",
        "| Source | Title | Relevance rank | Shared phrases "
        "| Top cited statement |",
        "|---|---|---|---|---|",
    ]
    for row in report.comparison_rows:
        citation = format_markdown_citation(report, row["Source"])
        markdown_lines.append(
            f"| {citation} | {escape_markdown(row['Title'])} "
            f"| {row['Relevance rank']} "
            f"| {escape_markdown(row['Shared phrases'])} "
            f"| {escape_markdown(row['Top cited statement'])} |"
        )
    markdown_lines += ["", "### Potential differences - review in context", ""]
    if len(report.sources) < 2:
        return markdown_lines + [SINGLE_SOURCE]
    if not report.differences:
        return markdown_lines + [NO_DIFFERENCES]
    markdown_lines += [
        DIFFERENCES_INTRO, "", "| Statement A | Statement B |", "|---|---|",
    ]
    for difference in report.differences:
        markdown_lines.append(
            f"| {format_markdown_statement(report, difference.left)} "
            f"| {format_markdown_statement(report, difference.right)} |"
        )
        markdown_lines.append(
            f"| *Phrase: {escape_markdown(difference.phrase)}; unit: "
            f"{escape_markdown(difference.unit)}; period: "
            f"{escape_markdown(difference.period)}* | |"
        )
    return markdown_lines


def render_markdown(report: Report) -> str:
    """Render the full report as Markdown with clickable citations.

    Args:
        report: Report to render.

    Returns:
        The Markdown document.
    """
    markdown_lines = [
        f"# Research report: {escape_markdown(report.topic)}", "",
        f"*Retrieved {escape_markdown(report.retrieved_at)} from "
        f"{len(report.sources)} public web page(s). {REPORT_NOTICE}*", "",
    ]
    markdown_lines += build_markdown_evidence(report)
    markdown_lines += build_markdown_keywords(report)
    markdown_lines += build_markdown_comparison(report)
    markdown_lines += ["", "## Limitations", ""]
    markdown_lines += [
        f"- {escape_markdown(limitation)}"
        for limitation in report.limitations
    ]
    markdown_lines += ["", "## Sources", ""]
    markdown_lines += [
        f"{source.number}. **{source.source_id}** "
        f"{escape_markdown(source.title)} - "
        f"<{encode_markdown_url(source.url)}> "
        f"(retrieved {escape_markdown(source.retrieved_at)})"
        for source in report.sources
    ]
    return "\n".join(markdown_lines) + "\n"


def escape_pdf_text(text: str) -> str:
    """Escape text for ReportLab markup and the built-in fonts.

    Args:
        text: Untrusted text.

    Returns:
        Markup-safe text limited to characters the fonts can draw.
    """
    single_line = re.sub(r"\s+", " ", str(text)).strip()
    drawable = single_line.encode("cp1252", errors="replace").decode("cp1252")
    return escape_xml(drawable)


def format_pdf_link(url: str, label: str) -> str:
    """Format a clickable ReportLab link.

    Args:
        url: Link target.
        label: Already-escaped link text.

    Returns:
        The ReportLab link markup.
    """
    href = escape_xml(url, {'"': "&quot;"})
    return f'<link href="{href}" color="blue">{label}</link>'


def format_pdf_citation(report: Report, source_id: str) -> str:
    """Format a clickable ``[S1]`` citation in ReportLab markup.

    Args:
        report: Report holding the source references.
        source_id: Source ID to cite.

    Returns:
        The ReportLab markup.
    """
    url = report.find_source(source_id).url
    return format_pdf_link(url, f"<u>[{source_id}]</u>")


def format_pdf_statement(report: Report, statement: Statement) -> str:
    """Format an escaped statement followed by its PDF citation.

    Args:
        report: Report holding the source references.
        statement: Statement to format.

    Returns:
        The ReportLab markup.
    """
    citation = format_pdf_citation(report, statement.source_id)
    return f"{escape_pdf_text(statement.text)} {citation}"


def create_pdf_styles() -> dict[str, ParagraphStyle]:
    """Create the paragraph styles used in the PDF.

    Returns:
        Styles keyed by role.
    """
    sample_styles = getSampleStyleSheet()
    body_style = ParagraphStyle(
        "Body", parent=sample_styles["BodyText"], fontSize=10, leading=13.5,
        alignment=TA_LEFT,
    )
    small_style = ParagraphStyle(
        "Small", parent=body_style, fontSize=8.5, leading=11,
    )
    meta_style = ParagraphStyle(
        "Meta", parent=small_style, textColor=colors.HexColor("#555555"),
    )
    return {
        "body": body_style, "small": small_style, "meta": meta_style,
        "title": sample_styles["Title"], "heading": sample_styles["Heading2"],
        "subheading": sample_styles["Heading3"],
    }


def create_bullet_list(
    entries: list[str], body_style: ParagraphStyle, numbered: bool = False,
) -> ListFlowable:
    """Create a bulleted or numbered PDF list.

    Args:
        entries: Markup for each list entry.
        body_style: Paragraph style for the entries.
        numbered: Whether to number the entries.

    Returns:
        The list flowable.
    """
    list_items = [
        ListItem(Paragraph(entry, body_style), leftIndent=12)
        for entry in entries
    ]
    if numbered:
        return ListFlowable(
            list_items, bulletType="1", start="1", leftIndent=14,
        )
    return ListFlowable(
        list_items, bulletType="bullet", leftIndent=14, bulletFontSize=8,
    )


def create_table_style() -> TableStyle:
    """Create the grid style shared by PDF tables.

    Returns:
        The table style.
    """
    return TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F0F0F0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ])


def build_pdf_evidence(report: Report, styles: dict) -> list:
    """Build the summary, findings, and per-source PDF sections.

    Args:
        report: Report to render.
        styles: Styles from ``create_pdf_styles``.

    Returns:
        PDF flowables.
    """
    body_style = styles["body"]
    flowables = [Paragraph("Executive summary", styles["heading"])]
    summary = [
        format_pdf_statement(report, statement)
        for statement in report.summary
    ]
    flowables.append(
        create_bullet_list(summary, body_style) if summary
        else Paragraph(NO_SUMMARY, body_style)
    )
    flowables.append(Paragraph("Main findings", styles["heading"]))
    findings = [
        format_pdf_statement(report, statement)
        for statement in report.findings
    ]
    flowables.append(
        create_bullet_list(findings, body_style, numbered=True) if findings
        else Paragraph(NO_FINDINGS, body_style)
    )
    flowables.append(
        Paragraph("Key extracted statements by source", styles["heading"])
    )
    for source_id, statements in report.statements_by_source:
        title = escape_pdf_text(report.find_source(source_id).title)
        flowables.append(
            Paragraph(f"{source_id}: {title}", styles["subheading"])
        )
        entries = [
            format_pdf_statement(report, statement)
            for statement in statements
        ]
        flowables.append(
            create_bullet_list(entries or [NO_STATEMENT], body_style)
        )
    return flowables


def build_pdf_keywords(report: Report, styles: dict) -> list:
    """Build the keywords and recurring topics PDF section.

    Args:
        report: Report to render.
        styles: Styles from ``create_pdf_styles``.

    Returns:
        PDF flowables.
    """
    keywords = escape_pdf_text(", ".join(report.keywords) or "None found")
    recurring = "; ".join(
        f"{escape_pdf_text(term)} ("
        + ", ".join(
            format_pdf_citation(report, source_id) for source_id in source_ids
        )
        + ")"
        for term, source_ids in report.recurring
    )
    return [
        Paragraph(
            "Important keywords and recurring topics", styles["heading"]
        ),
        Paragraph(f"<b>Keywords:</b> {keywords}", styles["body"]),
        Paragraph(
            f"<b>Recurring across pages:</b> {recurring or NO_RECURRING}",
            styles["body"],
        ),
    ]


def build_pdf_comparison(report: Report, styles: dict, width: float) -> list:
    """Build the source comparison and potential differences PDF sections.

    Args:
        report: Report to render.
        styles: Styles from ``create_pdf_styles``.
        width: Usable page width in points.

    Returns:
        PDF flowables.
    """
    small_style = styles["small"]
    header = [
        Paragraph(f"<b>{label}</b>", small_style)
        for label in ("Source", "Title", "Rank", "Shared phrases",
                      "Top cited statement")
    ]
    table_rows = [header] + [
        [
            Paragraph(format_pdf_citation(report, row["Source"]), small_style),
            Paragraph(escape_pdf_text(row["Title"]), small_style),
            Paragraph(str(row["Relevance rank"]), small_style),
            Paragraph(escape_pdf_text(row["Shared phrases"]), small_style),
            Paragraph(
                escape_pdf_text(row["Top cited statement"]), small_style
            ),
        ]
        for row in report.comparison_rows
    ]
    comparison_table = Table(
        table_rows, colWidths=[share * width for share in COMPARISON_WIDTHS],
        repeatRows=1,
    )
    comparison_table.setStyle(create_table_style())
    flowables = [
        Paragraph("Source comparison", styles["heading"]), comparison_table,
        Paragraph(
            "Potential differences - review in context", styles["subheading"]
        ),
    ]
    if len(report.sources) < 2:
        return flowables + [Paragraph(SINGLE_SOURCE, styles["body"])]
    if not report.differences:
        return flowables + [Paragraph(NO_DIFFERENCES, styles["body"])]
    flowables.append(Paragraph(DIFFERENCES_INTRO, styles["body"]))
    # Show each flagged pair side by side under a caption row.
    for difference in report.differences:
        caption = (
            f"<i>Phrase: {escape_pdf_text(difference.phrase)}; unit: "
            f"{escape_pdf_text(difference.unit)}; period: "
            f"{escape_pdf_text(difference.period)}</i>"
        )
        pair_table = Table([
            [Paragraph(caption, small_style), ""],
            [
                Paragraph(
                    format_pdf_statement(report, difference.left), small_style
                ),
                Paragraph(
                    format_pdf_statement(report, difference.right),
                    small_style,
                ),
            ],
        ], colWidths=[width / 2, width / 2])
        pair_style = create_table_style()
        pair_style.add("SPAN", (0, 0), (1, 0))
        pair_table.setStyle(pair_style)
        flowables += [Spacer(1, 2 * mm), KeepTogether(pair_table)]
    return flowables


def build_pdf_sources(report: Report, styles: dict) -> list:
    """Build the limitations and numbered sources PDF sections.

    Args:
        report: Report to render.
        styles: Styles from ``create_pdf_styles``.

    Returns:
        PDF flowables.
    """
    limitations = [
        escape_pdf_text(limitation) for limitation in report.limitations
    ]
    flowables = [
        Paragraph("Limitations", styles["heading"]),
        create_bullet_list(limitations, styles["body"]),
        Paragraph("Sources", styles["heading"]),
    ]
    for source in report.sources:
        link = format_pdf_link(source.url, escape_pdf_text(source.url))
        flowables.append(Paragraph(
            f"{source.number}. <b>{source.source_id}</b> "
            f"{escape_pdf_text(source.title)}<br/>{link} "
            f"(retrieved {escape_pdf_text(source.retrieved_at)})",
            styles["small"],
        ))
        flowables.append(Spacer(1, 1.5 * mm))
    return flowables


def draw_page_number(canvas, document) -> None:
    """Draw the page number in the bottom-right corner.

    Args:
        canvas: ReportLab canvas for the current page.
        document: Document being built.
    """
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def render_pdf(report: Report) -> bytes:
    """Render the full report as a paginated PDF with clickable links.

    Args:
        report: Report to render.

    Returns:
        The PDF file content.
    """
    styles = create_pdf_styles()
    page_width = A4[0] - 36 * mm
    flowables = [
        Paragraph(
            f"Research report: {escape_pdf_text(report.topic)}",
            styles["title"],
        ),
        Paragraph(
            f"Retrieved {escape_pdf_text(report.retrieved_at)} from "
            f"{len(report.sources)} public web page(s). {REPORT_NOTICE}",
            styles["meta"],
        ),
        Spacer(1, 4 * mm),
    ]
    flowables += build_pdf_evidence(report, styles)
    flowables += build_pdf_keywords(report, styles)
    flowables += build_pdf_comparison(report, styles, page_width)
    flowables += build_pdf_sources(report, styles)
    pdf_buffer = io.BytesIO()
    document = SimpleDocTemplate(
        pdf_buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=16 * mm, bottomMargin=18 * mm,
        title=f"Research report: {report.topic}",
        author="Local Research Assistant",
    )
    document.build(
        flowables, onFirstPage=draw_page_number,
        onLaterPages=draw_page_number,
    )
    return pdf_buffer.getvalue()
