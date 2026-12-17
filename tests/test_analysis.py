# Offline tests for the analysis stage (research/analysis.py).
#
# All inputs are short synthetic pages built inside this file, so the tests
# are fast, deterministic and need no internet access. They check that:
#   - the sentence splitter keeps abbreviations, decimals and quotes intact,
#   - relevant pages outrank unrelated ones, with ties broken by search order,
#   - stop-word-only topics are handled without errors,
#   - every selected sentence can be found verbatim in its cited page,
#   - an unrelated topic produces no findings,
#   - the TextRank fallback is disclosed when sentences share no words,
#   - recurring phrases must appear on at least two pages,
#   - the numeric comparison flags differing values only when the unit and
#     year match, and ignores different years or equal values,
#   - a single source reports that comparison needs another source.
#
# Usage:
#     python -m pytest tests/test_analysis.py -q
from research import analysis
from research.sources import Source


def create_source(source_id, search_rank, *paragraphs):
    """Create a synthetic source page.

    Args:
        source_id: Stable source ID.
        search_rank: Original search position.
        *paragraphs: Cleaned paragraphs.

    Returns:
        The source.
    """
    return Source(
        source_id=source_id, title=f"Page {source_id}",
        url=f"https://example.org/{source_id}",
        retrieved_at="2026-01-01 00:00 UTC", paragraphs=list(paragraphs),
        search_rank=search_rank,
    )


TREES_FIRST = create_source(
    "S1", 2,
    "Urban trees reduce summer temperatures in cities by providing shade. "
    "Tree canopy cover cools streets and sidewalks during heat waves.",
    "Researchers measured lower air temperatures under urban trees than in "
    "open areas nearby.",
)
TREES_SECOND = create_source(
    "S2", 3,
    "Planting urban trees is a common strategy to lower summer "
    "temperatures. Tree canopy cover also improves comfort for pedestrians.",
    "Dr. Smith noted that shade from urban trees lowers surface "
    "temperatures on hot days.",
)
UNRELATED = create_source(
    "S3", 1,
    "The stock market closed higher today as investors reacted to "
    "quarterly earnings reports.",
    "Analysts expect bond yields to remain stable for the rest of the "
    "fiscal quarter.",
)
TREE_TOPIC = "urban trees summer temperatures"
CANOPY_TOPIC = "tree canopy cover city"


def create_canopy_sources(first_year, second_year, first_value=20):
    """Create two pages stating canopy cover for the given years.

    Args:
        first_year: Year stated on the first page.
        second_year: Year stated on the second page.
        first_value: Percentage stated on the first page.

    Returns:
        The two sources.
    """
    return [
        create_source(
            "S1", 1,
            f"In {first_year}, tree canopy cover in the city was "
            f"{first_value}% of land area.",
        ),
        create_source(
            "S2", 2,
            f"In {second_year}, tree canopy cover in the city reached 35% "
            "of land area.",
        ),
    ]


def test_sentence_splitter_keeps_abbreviations_and_wording():
    """Test that abbreviations, decimals, and quotes stay intact."""
    paragraph = (
        'Dr. Smith studied U.S. cities. Trees cooled streets by 2.5 degrees. '
        '"Shade matters," she said. Next one!'
    )
    assert analysis.split_sentences(paragraph) == [
        "Dr. Smith studied U.S. cities.",
        "Trees cooled streets by 2.5 degrees.",
        '"Shade matters," she said.',
        "Next one!",
    ]


def test_relevant_page_outranks_unrelated_page():
    """Test that relevant text outranks unrelated text ranked first."""
    ranks = analysis.rank_sources(TREE_TOPIC, [UNRELATED, TREES_FIRST])
    assert [rank.source_id for rank in ranks] == ["S1", "S3"]
    assert ranks[0].matched and not ranks[1].matched
    assert ranks[1].tfidf_score == 0


def test_rank_ties_broken_by_search_order():
    """Test that equal scores fall back to the original search order."""
    first = create_source("S1", 1, "Nothing related here at all.")
    second = create_source("S2", 2, "Also nothing related.")
    ranks = analysis.rank_sources("volcano", [second, first])
    assert [rank.source_id for rank in ranks] == ["S1", "S2"]


def test_empty_vocabulary_is_handled():
    """Test that a stop-word-only topic gives zero scores without errors."""
    ranks = analysis.rank_sources("the and of", [TREES_FIRST, TREES_SECOND])
    assert [rank.tfidf_score for rank in ranks] == [0.0, 0.0]
    assert not any(rank.matched for rank in ranks)


def test_selected_sentences_trace_back_to_cited_source():
    """Test that every selection appears verbatim in its cited page."""
    pages = [TREES_FIRST, TREES_SECOND, UNRELATED]
    analysis_result = analysis.analyze_sources(TREE_TOPIC, pages)
    page_texts = {page.source_id: page.text for page in pages}
    selected = analysis_result.summary + analysis_result.findings
    assert analysis_result.topic_matched
    assert 1 <= len(analysis_result.summary) <= 3
    assert len(analysis_result.findings) <= 5
    for sentence in selected:
        assert sentence.text in page_texts[sentence.source_id]
        assert sentence.source_id != "S3"
    summary_sources = {
        sentence.source_id for sentence in analysis_result.summary[:2]
    }
    assert summary_sources == {"S1", "S2"}
    summary_texts = {sentence.text for sentence in analysis_result.summary}
    finding_texts = {sentence.text for sentence in analysis_result.findings}
    assert not summary_texts & finding_texts


def test_unrelated_topic_produces_no_findings():
    """Test that no findings are presented when nothing matches."""
    analysis_result = analysis.analyze_sources(
        "volcanic eruptions", [TREES_FIRST, UNRELATED]
    )
    assert not analysis_result.topic_matched
    assert analysis_result.summary == []
    assert analysis_result.findings == []
    assert any("matched the topic" in note for note in analysis_result.notes)


def test_textrank_fallback_is_disclosed():
    """Test that sentences without shared words fall back to relevance."""
    sentences = analysis.extract_sentences([create_source(
        "S1", 1,
        "Volcano monitoring stations track seismic signals across regions.",
        "Eruption forecasts depend on gas measurements from remote sensors.",
    )])
    ranked, similarity, notes = analysis.score_sentences(
        "volcano eruption", sentences
    )
    assert similarity.shape == (2, 2)
    assert len(ranked) == 2
    assert notes and "topic relevance" in notes[0]
    assert all(sentence.score == sentence.relevance for sentence in ranked)


def test_recurring_phrases_require_two_pages():
    """Test that recurring phrases span at least two distinct pages."""
    recurring = {
        keyword.term: keyword.source_ids
        for keyword in analysis.extract_recurring_keywords(
            [TREES_FIRST, TREES_SECOND, UNRELATED]
        )
    }
    assert set(recurring["urban trees"]) == {"S1", "S2"}
    assert "stock market" not in recurring
    assert analysis.extract_recurring_keywords([TREES_FIRST]) == []


def test_matching_unit_and_year_flags_potential_difference():
    """Test that same unit and year with different values is flagged."""
    analysis_result = analysis.analyze_sources(
        CANOPY_TOPIC, create_canopy_sources(2020, 2020)
    )
    assert len(analysis_result.differences) == 1
    difference = analysis_result.differences[0]
    assert difference.unit == "%" and difference.period == "2020"
    flagged_sources = {difference.left.source_id, difference.right.source_id}
    assert flagged_sources == {"S1", "S2"}


def test_different_years_do_not_trigger_numeric_comparison():
    """Test that values from different years are not compared."""
    analysis_result = analysis.analyze_sources(
        CANOPY_TOPIC, create_canopy_sources(2010, 2020)
    )
    assert analysis_result.differences == []


def test_matching_values_are_not_flagged():
    """Test that equal values for the same unit and year are not flagged."""
    analysis_result = analysis.analyze_sources(
        CANOPY_TOPIC, create_canopy_sources(2020, 2020, first_value=35)
    )
    assert analysis_result.differences == []


def test_single_source_notes_comparison_needs_another_source():
    """Test that one page reports that comparison needs another source."""
    analysis_result = analysis.analyze_sources("urban trees", [TREES_FIRST])
    assert any(
        "requires another source" in note for note in analysis_result.notes
    )
    assert list(analysis_result.df_comparison["Source"]) == ["S1"]
