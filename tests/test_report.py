# Offline tests for building and rendering the report (research/report.py).
#
# A two-page synthetic collection with one failed URL is analysed and turned
# into a report. The tests confirm that:
#   - every statement in the report maps back to the text of its source,
#   - the Markdown export has all sections, working [S1]-style links,
#     escaped webpage text, the failed URL in the limitations, and a
#     numbered source list,
#   - the PDF export is produced and contains clickable source links,
#   - a report cannot be built without at least one usable source.
#
# Exported files should still be opened by hand to check links, long lines
# and page breaks, as described in the README.
#
# Usage:
#     python -m pytest tests/test_report.py -q
import pytest

from research import analysis, report
from research.sources import FetchOutcome, Source, SourceCollection

LONG_TOKEN = "x" * 300


def create_collection():
    """Create a two-page collection with one failed result.

    Returns:
        The source collection.
    """
    first_source = Source(
        "S1", "Cooling [cities] with *trees*", "https://a.org/trees_(study)",
        "2026-01-01 10:00 UTC",
        [
            "In 2020, tree canopy cover in the city was 20% of land area "
            "according to the survey.",
            "Urban trees reduce summer temperatures by shading streets & "
            "sidewalks <during> heat waves.",
        ],
        1,
    )
    second_source = Source(
        "S2", "Heat and green space", "https://b.org/heat",
        "2026-01-01 10:01 UTC",
        [
            "In 2020, tree canopy cover in the city reached 35% of land area "
            "in the new estimate.",
            "Shade from urban trees lowers summer temperatures on pavement "
            f"during the hottest days. {LONG_TOKEN}",
        ],
        2,
    )
    collection = SourceCollection(
        topic="urban trees canopy cover summer temperatures",
        sources=[first_source, second_source],
    )
    collection.outcomes = [
        FetchOutcome(
            1, first_source.title, first_source.url, "used", "", "S1"
        ),
        FetchOutcome(
            2, second_source.title, second_source.url, "used", "", "S2"
        ),
        FetchOutcome(
            3, "Broken", "https://c.org/x", "failed",
            "Timed out while connecting or reading.",
        ),
    ]
    return collection


def build_test_report():
    """Build a report from the synthetic collection.

    Returns:
        The collection and its report.
    """
    collection = create_collection()
    analysis_result = analysis.analyze_sources(
        collection.topic, collection.sources
    )
    return collection, report.build_report(collection, analysis_result)


def test_every_statement_maps_to_its_source_text():
    """Test that every reported statement appears in its cited page."""
    collection, research_report = build_test_report()
    page_texts = {
        source.source_id: source.text for source in collection.sources
    }
    statements = research_report.summary + research_report.findings
    for source_id, source_statements in research_report.statements_by_source:
        assert all(
            statement.source_id == source_id
            for statement in source_statements
        )
        statements += source_statements
    for difference in research_report.differences:
        statements += [difference.left, difference.right]
    assert research_report.differences
    for statement in statements:
        assert statement.text in page_texts[statement.source_id]


def test_markdown_has_cited_links_escaping_and_sections():
    """Test Markdown sections, citation links, escaping, and sources."""
    research_report = build_test_report()[1]
    markdown_text = report.render_markdown(research_report)
    headings = (
        "## Executive summary", "## Main findings",
        "## Key extracted statements by source",
        "## Important keywords and recurring topics", "## Source comparison",
        "### Potential differences - review in context", "## Limitations",
        "## Sources",
    )
    for heading in headings:
        assert heading in markdown_text
    assert "[\\[S1\\]](https://a.org/trees_%28study%29)" in markdown_text
    assert "[\\[S2\\]](https://b.org/heat)" in markdown_text
    assert "Cooling \\[cities\\] with \\*trees\\*" in markdown_text
    assert "\\<during\\>" in markdown_text
    assert "Not used: https://c.org/x - Timed out" in markdown_text
    assert "1. **S1**" in markdown_text and "2. **S2**" in markdown_text
    for difference in research_report.differences:
        for statement in (difference.left, difference.right):
            formatted = report.format_markdown_statement(
                research_report, statement
            )
            assert formatted in markdown_text


def test_pdf_is_generated_with_links():
    """Test that a PDF with clickable source links is produced."""
    research_report = build_test_report()[1]
    pdf_bytes = report.render_pdf(research_report)
    assert pdf_bytes.startswith(b"%PDF") and len(pdf_bytes) > 2000
    assert b"/URI" in pdf_bytes and b"https://b.org/heat" in pdf_bytes


def test_report_requires_a_source():
    """Test that a report cannot be built without usable sources."""
    with pytest.raises(ValueError):
        report.build_report(
            SourceCollection(topic="topic"),
            analysis.analyze_sources("topic", []),
        )
