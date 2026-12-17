# Streamlit front end for the Automated Web Research & NLP Intelligence System.
#
# This module is the only entry point a user interacts with. It renders a
# single form with a topic field and a Research button, then coordinates the
# three pipeline stages found in the research package: collecting readable
# web pages (research.sources), analysing their text (research.analysis), and
# assembling the final cited report (research.report).
#
# While a search is in progress, a status panel shows each step, including
# which page is being fetched. When the run finishes, the page shows:
#   - a table of every search result with its extraction status and reason,
#   - the full report with clickable source IDs,
#   - an Analysis tab with relevance rankings, the source comparison table,
#     potential differences between sources, keywords and recurring topics,
#   - a Source text tab with the cleaned text of every page that was used,
#   - Markdown and PDF download buttons.
#
# The completed run is kept in Streamlit session state, so clicking a download
# button does not repeat the search. Submitting a new topic clears the old
# results first. Failures are shown as short plain-language messages.
#
# Usage (from the project root, inside the virtual environment):
#     python -m streamlit run app.py
# then open the local URL printed by Streamlit in a browser.
from __future__ import annotations

import pandas as pd
import streamlit as st

from research.analysis import AnalysisResult, analyze_sources
from research.report import (
    Report,
    build_report,
    encode_markdown_url,
    format_markdown_statement,
    render_markdown,
    render_pdf,
)
from research.sources import (
    SearchError,
    SourceCollection,
    clean_topic,
    collect_sources,
)

STATE_KEY = "research_state"
NO_PAGES_MESSAGE = (
    "None of the pages could be read, so no report was generated. The "
    "reasons for each page are listed below."
)
NO_RESULTS_MESSAGE = (
    "The search worked but returned no results. Try a broader or "
    "differently worded topic."
)


def collect_research_state(topic: str) -> dict:
    """Collect sources, analyze them, and build both report exports.

    Args:
        topic: Cleaned research topic.

    Returns:
        State for rendering: the collection, analysis, report, exports,
        or an ``error`` message.
    """
    with st.status("Researching...", expanded=True) as status_panel:
        try:
            collection = collect_sources(topic, progress=status_panel.write)
        except SearchError as error:
            status_panel.update(
                label="Search failed", state="error", expanded=False,
            )
            return {"error": (
                "The web search could not be completed. Check your internet "
                f"connection and try again in a minute. Details: {error}"
            )}
        if not collection.results or not collection.sources:
            status_panel.update(
                label="No usable pages", state="error", expanded=False,
            )
            message = (
                NO_PAGES_MESSAGE if collection.results else NO_RESULTS_MESSAGE
            )
            return {"collection": collection, "error": message}
        status_panel.write("Analyzing text...")
        analysis_result = analyze_sources(collection.topic, collection.sources)
        status_panel.write("Building report...")
        report = build_report(collection, analysis_result)
        status_panel.update(
            label=f"Done: {len(collection.sources)} page(s) analyzed",
            state="complete", expanded=False,
        )
    return {
        "collection": collection,
        "analysis": analysis_result,
        "report": report,
        "markdown": render_markdown(report),
        "pdf": render_pdf(report),
    }


def build_outcomes_table(collection: SourceCollection) -> pd.DataFrame:
    """Build the search result and extraction status table.

    Args:
        collection: Collected sources and outcomes.

    Returns:
        One row per search result.
    """
    return pd.DataFrame([
        {
            "Rank": outcome.rank,
            "Title": outcome.title,
            "URL": outcome.url,
            "Status": outcome.status,
            "Source ID": outcome.source_id or "",
            "Details": outcome.reason,
        }
        for outcome in collection.outcomes
    ])


def build_ranking_table(analysis_result: AnalysisResult) -> pd.DataFrame:
    """Build the relevance ranking table.

    Args:
        analysis_result: Analysis of the collected sources.

    Returns:
        One row per source in relevance order.
    """
    return pd.DataFrame([
        {
            "Rank": source_rank.rank,
            "Source": source_rank.source_id,
            "TF-IDF cosine": round(source_rank.tfidf_score, 4),
            "TF-IDF rank": source_rank.tfidf_rank,
            "BM25": round(source_rank.bm25_score, 3),
            "BM25 rank": source_rank.bm25_rank,
            "Average rank": source_rank.average_rank,
            "Search order": source_rank.search_rank,
        }
        for source_rank in analysis_result.ranks
    ])


def render_downloads(research_state: dict, report: Report) -> None:
    """Render the Markdown and PDF download buttons.

    Args:
        research_state: Completed research state with both exports.
        report: Report used to name the files.
    """
    file_stem = report.build_file_stem()
    markdown_column, pdf_column, spacer_column = st.columns([1, 1, 4])
    markdown_column.download_button(
        "Download Markdown", research_state["markdown"],
        file_name=f"{file_stem}.md", mime="text/markdown",
        use_container_width=True,
    )
    pdf_column.download_button(
        "Download PDF", research_state["pdf"], file_name=f"{file_stem}.pdf",
        mime="application/pdf", use_container_width=True,
    )


def render_differences(report: Report) -> None:
    """Render flagged statement pairs side by side.

    Args:
        report: Report holding the differences.
    """
    st.markdown("**Potential differences - review in context**")
    if len(report.sources) < 2:
        st.write("Comparison requires another source.")
    elif not report.differences:
        st.write(
            "No numeric differences were flagged. This does not mean the "
            "sources agree."
        )
    # Show both statements of each pair in adjacent columns.
    for difference in report.differences:
        st.caption(
            f"Phrase: {difference.phrase}; unit: {difference.unit}; "
            f"period: {difference.period}"
        )
        left_column, right_column = st.columns(2)
        left_column.markdown(
            f"> {format_markdown_statement(report, difference.left)}"
        )
        right_column.markdown(
            f"> {format_markdown_statement(report, difference.right)}"
        )


def render_analysis(analysis_result: AnalysisResult, report: Report) -> None:
    """Render rankings, comparison, differences, and keywords.

    Args:
        analysis_result: Analysis of the collected sources.
        report: Report built from the analysis.
    """
    for note in analysis_result.notes:
        st.info(note)
    st.markdown(
        "**Relevance ranking** (average of TF-IDF and BM25 rank positions)"
    )
    st.dataframe(
        build_ranking_table(analysis_result), hide_index=True,
        use_container_width=True,
    )
    st.markdown("**Source comparison**")
    st.dataframe(
        analysis_result.df_comparison, hide_index=True,
        use_container_width=True,
    )
    render_differences(report)
    st.markdown(
        "**Keywords:** " + (", ".join(report.keywords) or "None found")
    )
    recurring = "; ".join(
        f"{term} ({', '.join(source_ids)})"
        for term, source_ids in report.recurring
    )
    st.markdown(f"**Recurring across pages:** {recurring or 'None'}")


def render_source_text(collection: SourceCollection) -> None:
    """Render the cleaned text of each source in an expander.

    Args:
        collection: Collected sources.
    """
    for source in collection.sources:
        with st.expander(f"{source.source_id}: {source.title}"):
            st.markdown(
                f"[{source.url}]({encode_markdown_url(source.url)}), "
                f"retrieved {source.retrieved_at}"
            )
            st.text(source.text)


def render_research_state(research_state: dict) -> None:
    """Render errors, extraction status, the report, and downloads.

    Args:
        research_state: State returned by ``collect_research_state``.
    """
    collection = research_state.get("collection")
    if research_state.get("error"):
        st.error(research_state["error"])
    if collection and collection.outcomes:
        st.subheader("Search results and extraction status")
        st.dataframe(
            build_outcomes_table(collection), hide_index=True,
            use_container_width=True,
            column_config={"URL": st.column_config.LinkColumn("URL")},
        )
    if "report" not in research_state:
        return
    report = research_state["report"]
    if not report.topic_matched:
        st.warning(
            "The retrieved pages did not contain text matching the topic, "
            "so no findings are shown."
        )
    render_downloads(research_state, report)
    report_tab, analysis_tab, source_tab = st.tabs(
        ["Report", "Analysis", "Source text"]
    )
    with report_tab:
        st.markdown(research_state["markdown"])
    with analysis_tab:
        render_analysis(research_state["analysis"], report)
    with source_tab:
        render_source_text(collection)


def submit_topic(raw_topic: str) -> None:
    """Validate the topic, clear stale results, and store a new run.

    Args:
        raw_topic: Topic text entered in the form.
    """
    st.session_state.pop(STATE_KEY, None)
    try:
        topic = clean_topic(raw_topic)
    except ValueError as error:
        st.warning(str(error))
        return
    try:
        st.session_state[STATE_KEY] = collect_research_state(topic)
    except Exception as error:
        st.session_state[STATE_KEY] = {"error": (
            "Something went wrong while building the report. Please try "
            f"again. Details: {error}"
        )}


st.set_page_config(page_title="Web Research Assistant", layout="wide")
st.title("Web Research Assistant")
st.caption(
    "Searches the public web, reads up to five usable pages, and builds a "
    "cited, extractive report. Runs locally on CPU with no API keys required."
)
with st.form("research_form"):
    topic_input = st.text_input(
        "Research topic",
        placeholder="e.g. urban trees and summer temperatures",
    )
    submitted = st.form_submit_button("Research", type="primary")
if submitted:
    submit_topic(topic_input)
if STATE_KEY in st.session_state:
    render_research_state(st.session_state[STATE_KEY])
