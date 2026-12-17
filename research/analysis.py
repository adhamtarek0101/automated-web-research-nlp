# Analysis stage: rank pages, select evidence, extract keywords, compare.
#
# This module works only on the cleaned text produced by research.sources and
# needs no internet access, GPU, or downloaded models. Its steps are:
#
#   1. Sentence splitting with a small punctuation rule that keeps common
#      abbreviations (Dr., U.S., e.g.) intact. Each sentence keeps its
#      original wording, source ID and position; a separate lowercase copy is
#      used for scoring only.
#   2. Page ranking with TF-IDF cosine similarity and BM25. Pages matching
#      topic terms come first; within each group, the two result orders are
#      combined by average rank position, with ties broken by search order.
#      Raw scores are never added together. Empty vocabularies are handled.
#   3. Sentence selection: up to 40 topic-relevant sentences per page are
#      linked in a weighted similarity graph and scored with NetworkX
#      PageRank (TextRank). If the graph has no edges, topic relevance is
#      used instead and the fallback is noted in the report.
#   4. Up to three executive summary sentences and five main findings are
#      chosen, preferring different sources and skipping near duplicates.
#   5. Keywords are the highest-weighted TF-IDF unigrams and bigrams; a
#      phrase is called recurring only when it appears on two or more pages.
#   6. Source comparison: a pandas table of rank, shared phrases and top
#      statement per page, plus a cautious numeric check that flags similar
#      sentences from different pages only when they share a subject phrase,
#      the same explicit year, and the same unit but give different values.
#
# If no sentence matches the topic, no findings are returned and a note says
# so, instead of presenting unrelated text.
#
# Usage:
#     from research.analysis import analyze_sources
#     analysis_result = analyze_sources(collection.topic, collection.sources)
#     for sentence in analysis_result.summary:
#         print(sentence.source_id, sentence.text)
from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    TfidfVectorizer,
)
from sklearn.metrics.pairwise import cosine_similarity

from .sources import Source

MAX_SENTENCES_PER_PAGE = 40
SUMMARY_SIZE = 3
FINDINGS_SIZE = 5
STATEMENTS_PER_SOURCE = 3
KEYWORD_COUNT = 15
RECURRING_COUNT = 10
PHRASE_POOL_SIZE = 40
NEAR_DUPLICATE_SIMILARITY = 0.7
COMPARISON_SIMILARITY = 0.2
MAX_DIFFERENCES = 5
MIN_SENTENCE_CHARS = 30
MIN_SENTENCE_WORDS = 5
MAX_SENTENCE_WORDS = 80
ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
    "etc.", "e.g.", "i.e.", "fig.", "no.", "approx.", "inc.", "ltd.",
    "co.", "corp.", "u.s.", "u.k.", "jan.", "feb.", "mar.", "apr.",
    "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.", "al.",
}
SENTENCE_BOUNDARY = re.compile(
    r"(?:(?<=[.!?])|(?<=[.!?][\"'\u201d\u2019)\]]))\s+"
    r"(?=[\"'\u201c\u2018(\[]?[A-Z0-9])"
)
YEAR_PATTERN = re.compile(r"\b(1[89]\d{2}|20\d{2})\b")
QUANTITY_PATTERN = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|percent\b|per cent\b|°\s?[CF]\b|"
    r"degrees?\s+(?:celsius|fahrenheit|c|f)\b|"
    r"kilomet(?:er|re)s?\b|km\b|miles?\b|kilograms?\b|kg\b|tonnes?\b|"
    r"tons?\b|million\b|billion\b|hectares?\b|acres?\b)",
    re.I,
)
UNIT_PREFIXES = (
    ("kilomet", "km"), ("km", "km"), ("mile", "miles"),
    ("kilogram", "kg"), ("kg", "kg"), ("tonne", "tonnes"), ("ton", "tons"),
    ("hectare", "hectares"), ("acre", "acres"),
)
COMPARISON_COLUMNS = [
    "Source", "Title", "Relevance rank", "Shared phrases",
    "Top cited statement",
]


@dataclass
class Sentence:
    """Store one sentence with its source, position, and scores."""

    source_id: str
    paragraph_index: int
    position: int
    text: str
    normalized_text: str
    relevance: float = 0.0
    score: float = 0.0


@dataclass
class SourceRank:
    """Store the TF-IDF, BM25, and combined relevance ranks of a page."""

    source_id: str
    search_rank: int
    tfidf_score: float
    bm25_score: float
    tfidf_rank: int
    bm25_rank: int
    average_rank: float
    rank: int
    matched: bool


@dataclass
class Keyword:
    """Store a keyword phrase, its total weight, and its source pages."""

    term: str
    weight: float
    source_ids: list[str]


@dataclass
class Difference:
    """Store two similar sentences that report different values."""

    phrase: str
    unit: str
    period: str
    left: Sentence
    right: Sentence
    left_values: list[str]
    right_values: list[str]


@dataclass
class AnalysisResult:
    """Group every analysis output used by the report and interface."""

    topic: str
    topic_matched: bool
    ranks: list[SourceRank]
    candidates: list[Sentence]
    summary: list[Sentence]
    findings: list[Sentence]
    statements_by_source: dict[str, list[Sentence]]
    keywords: list[Keyword]
    recurring: list[Keyword]
    df_comparison: pd.DataFrame
    differences: list[Difference]
    notes: list[str] = field(default_factory=list)


def check_abbreviation(sentence: str) -> bool:
    """Check whether a sentence piece ends with an abbreviation or initial.

    Args:
        sentence: Sentence piece produced by the boundary split.

    Returns:
        True when the next piece belongs to the same sentence.
    """
    last_word = sentence.rsplit(" ", 1)[-1].lower()
    is_initial = re.fullmatch(r"\(?[a-z]\.", last_word) is not None
    return last_word in ABBREVIATIONS or is_initial


def split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph on sentence punctuation, keeping abbreviations.

    Args:
        paragraph: Cleaned paragraph text.

    Returns:
        Sentences with their original wording.
    """
    pieces: list[str] = []
    piece_start = 0
    for boundary in SENTENCE_BOUNDARY.finditer(paragraph):
        pieces.append(paragraph[piece_start:boundary.start()])
        piece_start = boundary.end()
    pieces.append(paragraph[piece_start:])
    sentences: list[str] = []
    # Merge pieces that were split after an abbreviation.
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if sentences and check_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def normalize_text(text: str) -> str:
    """Lowercase text and strip punctuation for scoring.

    Args:
        text: Original text.

    Returns:
        The normalized scoring copy.
    """
    lowered_text = re.sub(r"[^a-z0-9%.\s]", " ", text.lower())
    return re.sub(r"\s+", " ", lowered_text).strip()


def fold_plural(token: str) -> str:
    """Fold simple English plurals so "trees" matches "tree".

    Args:
        token: Lowercase word.

    Returns:
        The singular form for simple plurals, otherwise the word.
    """
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    keeps_s = token.endswith(("ss", "us", "is"))
    if len(token) > 3 and token.endswith("s") and not keeps_s:
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Tokenize text into content words for scoring.

    Args:
        text: Text to tokenize.

    Returns:
        Lowercase tokens without stop words, with plurals folded.
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [
        fold_plural(word) for word in words
        if len(word) > 1 and word not in ENGLISH_STOP_WORDS
    ]


def create_scoring_vectorizer() -> TfidfVectorizer:
    """Create the TF-IDF vectorizer used for relevance scoring.

    Returns:
        A vectorizer that uses ``tokenize``.
    """
    return TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False,
        sublinear_tf=True,
    )


def compute_topic_similarity(topic: str, texts: list[str]) -> np.ndarray:
    """Compute TF-IDF cosine similarity between the topic and each text.

    Args:
        topic: Research topic.
        texts: Normalized texts to score.

    Returns:
        One similarity per text; zeros when the vocabulary is empty.
    """
    try:
        tfidf_matrix = create_scoring_vectorizer().fit_transform(
            [topic, *texts]
        )
    except ValueError:
        return np.zeros(len(texts))
    return cosine_similarity(tfidf_matrix[0], tfidf_matrix[1:]).ravel()


def check_sentence_length(text: str) -> bool:
    """Check that a sentence is long enough and not overly long.

    Args:
        text: Sentence text.

    Returns:
        True when the sentence is usable for analysis.
    """
    word_count = len(text.split())
    long_enough = len(text) >= MIN_SENTENCE_CHARS
    word_count_ok = MIN_SENTENCE_WORDS <= word_count <= MAX_SENTENCE_WORDS
    return long_enough and word_count_ok


def extract_sentences(sources: list[Source]) -> list[Sentence]:
    """Extract usable sentences with their source ID and position.

    Args:
        sources: Usable pages.

    Returns:
        Sentences in source and document order.
    """
    sentences: list[Sentence] = []
    for source in sources:
        position = 0
        # Number sentences within each page in document order.
        for paragraph_index, paragraph in enumerate(source.paragraphs):
            for text in split_sentences(paragraph):
                if not check_sentence_length(text):
                    continue
                sentences.append(Sentence(
                    source.source_id, paragraph_index, position, text,
                    normalize_text(text),
                ))
                position += 1
    return sentences


def compute_rank_positions(
    scores: list[float], search_ranks: list[int],
) -> list[int]:
    """Convert scores to rank positions, breaking ties by search order.

    Args:
        scores: Score per page; higher is better.
        search_ranks: Original search position per page.

    Returns:
        The 1-based rank position per page.
    """
    ranking_order = sorted(
        range(len(scores)),
        key=lambda index: (-scores[index], search_ranks[index]),
    )
    rank_positions = [0] * len(scores)
    for position, page_index in enumerate(ranking_order, start=1):
        rank_positions[page_index] = position
    return rank_positions


def compute_bm25_scores(query: list[str], documents: list[list[str]]):
    """Compute BM25 scores, returning zeros when there is nothing to match.

    Args:
        query: Topic tokens.
        documents: Tokens per page.

    Returns:
        One BM25 score per page.
    """
    if not query or not any(documents):
        return np.zeros(len(documents))
    padded_documents = [tokens or ["_empty_"] for tokens in documents]
    return BM25Okapi(padded_documents).get_scores(query)


def rank_sources(topic: str, sources: list[Source]) -> list[SourceRank]:
    """Rank matching pages before non-matching pages, then combine rank positions.

    Raw scores are never added because their scales differ.

    Args:
        topic: Research topic.
        sources: Usable pages.

    Returns:
        Source ranks sorted from most to least relevant.
    """
    if not sources:
        return []
    texts = [normalize_text(source.text) for source in sources]
    search_ranks = [source.search_rank for source in sources]
    tfidf_scores = [
        float(score) for score in compute_topic_similarity(topic, texts)
    ]
    query = tokenize(topic)
    documents = [tokenize(text) for text in texts]
    bm25_scores = [
        float(score) for score in compute_bm25_scores(query, documents)
    ]
    matched = [bool(set(query) & set(tokens)) for tokens in documents]
    tfidf_ranks = compute_rank_positions(tfidf_scores, search_ranks)
    bm25_ranks = compute_rank_positions(bm25_scores, search_ranks)
    average_ranks = [
        (tfidf_rank + bm25_rank) / 2
        for tfidf_rank, bm25_rank in zip(tfidf_ranks, bm25_ranks)
    ]
    final_order = sorted(
        range(len(sources)),
        key=lambda index: (
            not (matched[index] or tfidf_scores[index] > 0),
            average_ranks[index], search_ranks[index],
        ),
    )
    return [
        SourceRank(
            sources[index].source_id, search_ranks[index],
            tfidf_scores[index], bm25_scores[index], tfidf_ranks[index],
            bm25_ranks[index], average_ranks[index], position,
            matched[index] or tfidf_scores[index] > 0,
        )
        for position, index in enumerate(final_order, start=1)
    ]


def filter_relevant_sentences(
    sentences: list[Sentence], per_page: int,
) -> list[Sentence]:
    """Keep the most topic-relevant sentences of each page.

    Args:
        sentences: Sentences with relevance already set.
        per_page: Maximum sentences kept per page.

    Returns:
        Relevant sentences in source and document order.
    """
    sentences_by_source: dict[str, list[Sentence]] = {}
    for sentence in sentences:
        if sentence.relevance > 0:
            sentences_by_source.setdefault(
                sentence.source_id, []
            ).append(sentence)
    relevant_sentences: list[Sentence] = []
    # Take the top sentences per page, then restore document order.
    for page_sentences in sentences_by_source.values():
        page_sentences.sort(
            key=lambda sentence: (-sentence.relevance, sentence.position)
        )
        relevant_sentences.extend(sorted(
            page_sentences[:per_page], key=lambda sentence: sentence.position,
        ))
    return relevant_sentences


def compute_sentence_similarity(sentences: list[Sentence]) -> np.ndarray:
    """Compute pairwise TF-IDF cosine similarity between sentences.

    Args:
        sentences: Candidate sentences.

    Returns:
        A square similarity matrix; zeros if the vocabulary is empty.
    """
    try:
        tfidf_matrix = create_scoring_vectorizer().fit_transform(
            [sentence.normalized_text for sentence in sentences]
        )
    except ValueError:
        return np.zeros((len(sentences), len(sentences)))
    return cosine_similarity(tfidf_matrix)


def compute_textrank(similarity: np.ndarray) -> dict[int, float] | None:
    """Compute PageRank over the positive sentence similarity graph.

    Args:
        similarity: Square sentence similarity matrix.

    Returns:
        Score per sentence index, or None if the graph has no edges or
        PageRank does not converge.
    """
    sentence_graph = nx.Graph()
    sentence_graph.add_nodes_from(range(len(similarity)))
    # Connect every pair of sentences that shares vocabulary.
    for first, second in combinations(range(len(similarity)), 2):
        if similarity[first, second] > 0:
            sentence_graph.add_edge(
                first, second, weight=float(similarity[first, second])
            )
    if sentence_graph.number_of_edges() == 0:
        return None
    try:
        return nx.pagerank(sentence_graph, weight="weight")
    except nx.PowerIterationFailedConvergence:
        return None


def score_sentences(
    topic: str,
    sentences: list[Sentence],
    per_page: int = MAX_SENTENCES_PER_PAGE,
) -> tuple[list[Sentence], np.ndarray, list[str]]:
    """Score topic-relevant sentences with TextRank.

    Args:
        topic: Research topic.
        sentences: All extracted sentences.
        per_page: Maximum sentences kept per page.

    Returns:
        Candidates sorted by score, their similarity matrix in the same
        order, and notes disclosing any fallback.
    """
    notes: list[str] = []
    if not sentences:
        return [], np.zeros((0, 0)), notes
    relevance_scores = compute_topic_similarity(
        topic, [sentence.normalized_text for sentence in sentences]
    )
    for sentence, relevance in zip(sentences, relevance_scores):
        sentence.relevance = float(relevance)
    candidates = filter_relevant_sentences(sentences, per_page)
    if not candidates:
        return [], np.zeros((0, 0)), notes
    similarity = compute_sentence_similarity(candidates)
    textrank_scores = compute_textrank(similarity)
    if textrank_scores is None:
        notes.append(
            "TextRank could not be used (no shared vocabulary or no "
            "convergence), so sentences are ordered by topic relevance."
        )
    for index, candidate in enumerate(candidates):
        candidate.score = (
            textrank_scores[index] if textrank_scores is not None
            else candidate.relevance
        )
    score_order = sorted(
        range(len(candidates)),
        key=lambda index: (
            -candidates[index].score, -candidates[index].relevance,
            candidates[index].position,
        ),
    )
    ranked_candidates = [candidates[index] for index in score_order]
    ranked_similarity = similarity[np.ix_(score_order, score_order)]
    return ranked_candidates, ranked_similarity, notes


def check_distinct(
    candidate_index: int,
    compared_indexes: list[int],
    ranked: list[Sentence],
    similarity: np.ndarray,
) -> bool:
    """Check that a sentence is not a near duplicate of compared ones.

    Args:
        candidate_index: Index of the sentence to check.
        compared_indexes: Indexes of already chosen or excluded sentences.
        ranked: Candidate sentences.
        similarity: Similarity matrix aligned with ``ranked``.

    Returns:
        True when the sentence is distinct from every compared sentence.
    """
    candidate = ranked[candidate_index]
    return all(
        similarity[candidate_index, other] < NEAR_DUPLICATE_SIMILARITY
        and candidate.normalized_text != ranked[other].normalized_text
        for other in compared_indexes
    )


def select_distinct_sentences(
    ranked: list[Sentence],
    similarity: np.ndarray,
    limit: int,
    excluded: set[int] | None = None,
) -> list[int]:
    """Select up to ``limit`` distinct sentences, preferring new sources.

    Args:
        ranked: Candidate sentences sorted by score.
        similarity: Similarity matrix aligned with ``ranked``.
        limit: Maximum number of sentences.
        excluded: Indexes that must not be chosen or duplicated.

    Returns:
        Indexes of the chosen sentences in selection order.
    """
    excluded = set(excluded or ())
    chosen: list[int] = []
    # First pass prefers unused sources; second pass fills from any source.
    for prefer_new_source in (True, False):
        for index, candidate in enumerate(ranked):
            if len(chosen) >= limit:
                return chosen
            used_sources = {ranked[other].source_id for other in chosen}
            if prefer_new_source and candidate.source_id in used_sources:
                continue
            if index in excluded or index in chosen:
                continue
            compared = [*chosen, *excluded]
            if check_distinct(index, compared, ranked, similarity):
                chosen.append(index)
    return chosen


def extract_keywords(
    sources: list[Source], count: int = KEYWORD_COUNT,
) -> list[Keyword]:
    """Extract the highest-weighted TF-IDF unigrams and bigrams.

    Args:
        sources: Usable pages.
        count: Maximum number of keywords.

    Returns:
        Keywords sorted by total TF-IDF weight across pages.
    """
    if not sources:
        return []
    vectorizer = TfidfVectorizer(
        stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z-]+\b",
    )
    try:
        tfidf_matrix = vectorizer.fit_transform(
            [source.text for source in sources]
        )
    except ValueError:
        return []
    terms = vectorizer.get_feature_names_out()
    total_weights = np.asarray(tfidf_matrix.sum(axis=0)).ravel()
    presence = (tfidf_matrix > 0).toarray()
    top_terms = np.argsort(-total_weights, kind="stable")[:count]
    return [
        Keyword(
            str(terms[term_index]), float(total_weights[term_index]),
            [
                source.source_id
                for source_index, source in enumerate(sources)
                if presence[source_index, term_index]
            ],
        )
        for term_index in top_terms
    ]


def extract_recurring_keywords(
    sources: list[Source], count: int = RECURRING_COUNT,
) -> list[Keyword]:
    """Extract keyword phrases that appear on at least two distinct pages.

    Args:
        sources: Usable pages.
        count: Maximum number of recurring phrases.

    Returns:
        Recurring keywords sorted by weight; empty with one page.
    """
    if len(sources) < 2:
        return []
    all_keywords = extract_keywords(sources, count=10_000)
    return [
        keyword for keyword in all_keywords
        if len(set(keyword.source_ids)) >= 2
    ][:count]


def normalize_unit(raw_unit: str) -> str:
    """Map a matched unit spelling to one canonical unit.

    Args:
        raw_unit: Unit text found next to a number.

    Returns:
        The canonical unit.
    """
    unit = re.sub(r"\s+", " ", raw_unit.lower())
    if unit in ("%", "percent", "per cent"):
        return "%"
    if unit.startswith(("°", "degree")):
        return "°F" if unit.endswith(("f", "fahrenheit")) else "°C"
    for prefix, canonical_unit in UNIT_PREFIXES:
        if unit.startswith(prefix):
            return canonical_unit
    return unit


def extract_quantities(text: str) -> dict[str, set[str]]:
    """Extract numeric values grouped by canonical unit.

    Args:
        text: Sentence text.

    Returns:
        Mapping of unit to the set of values found.
    """
    quantities: dict[str, set[str]] = {}
    for quantity in QUANTITY_PATTERN.finditer(text):
        value = quantity.group("value").replace(",", "")
        if "." in value:
            value = value.rstrip("0").rstrip(".")
        unit = normalize_unit(quantity.group("unit"))
        quantities.setdefault(unit, set()).add(value)
    return quantities


def find_shared_phrase(
    phrases: list[str], left_text: str, right_text: str,
) -> str | None:
    """Find the first keyword phrase present in both sentences.

    Args:
        phrases: Candidate subject phrases.
        left_text: Lowercase first sentence.
        right_text: Lowercase second sentence.

    Returns:
        The shared phrase, or None.
    """
    for phrase in phrases:
        phrase_pattern = rf"\b{re.escape(phrase)}\b"
        in_left = re.search(phrase_pattern, left_text)
        if in_left and re.search(phrase_pattern, right_text):
            return phrase
    return None


def find_differences(
    candidates: list[Sentence],
    similarity: np.ndarray,
    phrases: list[str],
    limit: int = MAX_DIFFERENCES,
) -> list[Difference]:
    """Flag similar sentences from different pages with differing values.

    A pair is flagged only when both sentences share a subject phrase,
    state the same explicit years, and give disjoint values for the same
    unit. Unclear comparisons are skipped.

    Args:
        candidates: Candidate sentences.
        similarity: Similarity matrix aligned with ``candidates``.
        phrases: Keyword phrases treated as subjects.
        limit: Maximum number of flagged pairs.

    Returns:
        Potential differences for review in context.
    """
    years = [
        frozenset(YEAR_PATTERN.findall(sentence.text))
        for sentence in candidates
    ]
    quantities = [extract_quantities(sentence.text) for sentence in candidates]
    differences: list[Difference] = []
    used_indexes: set[int] = set()
    # Compare every pair of sentences from different pages.
    for first, second in combinations(range(len(candidates)), 2):
        if len(differences) >= limit:
            break
        left, right = candidates[first], candidates[second]
        same_source = left.source_id == right.source_id
        if same_source or used_indexes & {first, second}:
            continue
        if similarity[first, second] < COMPARISON_SIMILARITY:
            continue
        if not years[first] or years[first] != years[second]:
            continue
        phrase = find_shared_phrase(
            phrases, left.text.lower(), right.text.lower()
        )
        if phrase is None:
            continue
        shared_units = sorted(set(quantities[first]) & set(quantities[second]))
        for unit in shared_units:
            left_values = quantities[first][unit]
            right_values = quantities[second][unit]
            if left_values.isdisjoint(right_values):
                differences.append(Difference(
                    phrase, unit, ", ".join(sorted(years[first])), left,
                    right, sorted(left_values), sorted(right_values),
                ))
                used_indexes.update((first, second))
                break
    return differences


def build_comparison_table(
    sources: list[Source],
    ranks: list[SourceRank],
    recurring: list[Keyword],
    statements: dict[str, list[Sentence]],
) -> pd.DataFrame:
    """Build the per-source comparison table.

    Args:
        sources: Usable pages.
        ranks: Source ranks in relevance order.
        recurring: Phrases found on at least two pages.
        statements: Top statements per source ID.

    Returns:
        One row per source with rank, shared phrases, and top statement.
    """
    titles = {source.source_id: source.title for source in sources}
    comparison_rows = []
    for source_rank in ranks:
        shared_phrases = [
            keyword.term for keyword in recurring
            if source_rank.source_id in keyword.source_ids
        ][:5]
        top_statements = statements.get(source_rank.source_id) or []
        comparison_rows.append({
            "Source": source_rank.source_id,
            "Title": titles[source_rank.source_id],
            "Relevance rank": source_rank.rank,
            "Shared phrases": ", ".join(shared_phrases) or "None found",
            "Top cited statement": (
                top_statements[0].text if top_statements
                else "No topic-relevant statement found."
            ),
        })
    return pd.DataFrame(comparison_rows, columns=COMPARISON_COLUMNS)


def group_statements_by_source(
    ranked: list[Sentence],
) -> dict[str, list[Sentence]]:
    """Group the highest-scoring statements of each source.

    Args:
        ranked: Candidate sentences sorted by score.

    Returns:
        Up to ``STATEMENTS_PER_SOURCE`` sentences per source ID.
    """
    statements: dict[str, list[Sentence]] = {}
    for sentence in ranked:
        source_statements = statements.setdefault(sentence.source_id, [])
        if len(source_statements) < STATEMENTS_PER_SOURCE:
            source_statements.append(sentence)
    return statements


def analyze_sources(topic: str, sources: list[Source]) -> AnalysisResult:
    """Analyze usable pages and select cited, topic-relevant evidence.

    Args:
        topic: Research topic.
        sources: Usable pages.

    Returns:
        The full analysis result; findings are empty when nothing
        matches the topic.
    """
    ranks = rank_sources(topic, sources)
    ranked, similarity, notes = score_sentences(
        topic, extract_sentences(sources)
    )
    topic_matched = bool(ranked) and any(rank.matched for rank in ranks)
    summary_indexes = select_distinct_sentences(
        ranked, similarity, SUMMARY_SIZE
    )
    finding_indexes = select_distinct_sentences(
        ranked, similarity, FINDINGS_SIZE, excluded=set(summary_indexes),
    )
    statements = group_statements_by_source(ranked) if topic_matched else {}
    recurring = extract_recurring_keywords(sources)
    differences = []
    if topic_matched and len(sources) > 1:
        phrase_pool = [
            keyword.term
            for keyword in extract_keywords(sources, count=PHRASE_POOL_SIZE)
        ]
        differences = find_differences(ranked, similarity, phrase_pool)
    if len(sources) == 1:
        notes.append(
            "Only one usable page was found; source comparison requires "
            "another source."
        )
    if not topic_matched:
        notes.append(
            "None of the retrieved text matched the topic terms, so no "
            "findings are presented."
        )
    return AnalysisResult(
        topic=topic,
        topic_matched=topic_matched,
        ranks=ranks,
        candidates=ranked,
        summary=(
            [ranked[index] for index in summary_indexes]
            if topic_matched else []
        ),
        findings=(
            [ranked[index] for index in finding_indexes]
            if topic_matched else []
        ),
        statements_by_source=statements,
        keywords=extract_keywords(sources),
        recurring=recurring,
        df_comparison=build_comparison_table(
            sources, ranks, recurring, statements
        ),
        differences=differences,
        notes=notes,
    )
