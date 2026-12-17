# Offline tests for the source collection stage (research/sources.py).
#
# The search provider and all HTTP requests are replaced with small
# in-memory fakes, so these tests never touch the network. They cover:
#   - rejecting blank topics,
#   - removing duplicate search results and URL fragments,
#   - telling a search provider error apart from an empty result list,
#   - cleaning noisy HTML (headers, navigation, sidebars, repeats),
#   - falling back to body paragraphs when there is no article or main,
#   - partial success when one page times out,
#   - skipping duplicate content, PDFs and restricted pages,
#   - continuing after failures until five usable pages are collected,
#   - reporting reasons when no page is readable,
#   - respecting robots.txt and the response size limit.
#
# Usage:
#     python -m pytest tests/test_sources.py -q
import pytest
import requests

from research import sources

ARTICLE_TEMPLATE = """
<html lang="en"><head><style>p {{color: red}}</style>
<script>var counter = 1;</script></head>
<body>
<header><p>Site header text that is long enough to be a paragraph.</p></header>
<nav><p>Home | About | Contact | Subscribe to our newsletter today.</p></nav>
<div class="sidebar"><p>Sidebar promotion text that must not appear.</p></div>
<main><article>
  <h1>Heading</h1>
  <p>{article_text}</p>
  <p>Street trees   lower surface temperatures by shading pavement.</p>
  <p>Street trees lower surface temperatures by shading pavement.</p>
  <p>Short.</p>
</article></main>
<footer><p>Copyright notice and footer links that are long enough.</p></footer>
</body></html>
"""


class FakeResponse:
    """Imitate the parts of a streaming ``requests`` response we use."""

    def __init__(
        self, status=200, text="", content_type="text/html; charset=utf-8",
    ):
        """Initialize the fake response.

        Args:
            status: HTTP status code.
            text: Response body.
            content_type: Value of the Content-Type header.
        """
        self.status_code = status
        self.text = text
        self.headers = {"Content-Type": content_type}
        self.encoding = "utf-8"
        self.url = "https://example.org/"

    def iter_content(self, chunk_size=65536):
        """Yield the body in chunks.

        Args:
            chunk_size: Maximum bytes per chunk.

        Yields:
            Byte chunks of the body.
        """
        body = self.text.encode()
        for chunk_start in range(0, len(body), chunk_size):
            yield body[chunk_start:chunk_start + chunk_size]

    def close(self):
        """Close the response."""


class FakeSession:
    """Map URLs to fake responses or exceptions and record requests."""

    def __init__(self, pages):
        """Initialize the fake session.

        Args:
            pages: Mapping of URL to response or exception.
        """
        self.pages = pages
        self.requested_urls = []

    def get(self, url, **kwargs):
        """Return the configured response for a URL.

        Args:
            url: Requested address.
            **kwargs: Ignored request options.

        Returns:
            The configured response, or a 404 response.

        Raises:
            Exception: The configured exception for the URL.
        """
        self.requested_urls.append(url)
        page = self.pages.get(url)
        if page is None:
            return FakeResponse(status=404)
        if isinstance(page, Exception):
            raise page
        return page


def build_article(article_text):
    """Build a noisy HTML page around one article paragraph.

    Args:
        article_text: Text of the first article paragraph.

    Returns:
        The page HTML.
    """
    return ARTICLE_TEMPLATE.format(article_text=article_text)


def create_searcher(*urls):
    """Create a fake searcher returning the given URLs in order.

    Args:
        *urls: Result URLs.

    Returns:
        A function with the searcher signature.
    """
    def search_fake(query, max_results):
        """Return fake search results.

        Args:
            query: Ignored query.
            max_results: Ignored limit.

        Returns:
            Result dictionaries with snippets.
        """
        return [
            {"title": f"Title {rank}", "href": url, "body": "snippet text"}
            for rank, url in enumerate(urls)
        ]
    return search_fake


def allow_all(url):
    """Allow every URL, replacing the robots.txt check.

    Args:
        url: Ignored address.

    Returns:
        Always True.
    """
    return True


def test_blank_topic_rejected():
    """Test that blank topics are rejected and whitespace is collapsed."""
    with pytest.raises(ValueError):
        sources.clean_topic("   \n ")
    assert sources.clean_topic("  urban   trees ") == "urban trees"


def test_search_removes_duplicate_urls_and_fragments():
    """Test that duplicate URLs differing by fragment or slash are merged."""
    searcher = create_searcher(
        "https://a.org/page#top", "https://A.org/page/", "https://b.org/x",
    )
    search_results = sources.search_web("topic", searcher)
    assert [result.url for result in search_results] == [
        "https://a.org/page#top", "https://b.org/x",
    ]
    assert [result.rank for result in search_results] == [1, 2]


def test_search_provider_error_differs_from_no_results():
    """Test that provider failures raise while empty results do not."""
    def search_failing(query, max_results):
        """Raise a provider error.

        Args:
            query: Ignored query.
            max_results: Ignored limit.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("rate limited")
    with pytest.raises(sources.SearchError):
        sources.search_web("topic", search_failing)
    assert sources.search_web("topic", lambda query, limit: []) == []


def test_ddgs_search_uses_yahoo_and_discards_relative_links(monkeypatch):
    """Test Yahoo results fall back when they contain too few usable URLs."""
    calls = []

    class FakeDDGS:
        def text(self, query, **kwargs):
            calls.append((query, kwargs))
            if kwargs["backend"] == "yahoo":
                return [
                    {"title": "Redirect", "href": "/go/v1/not-a-destination"},
                    {"title": "Result", "href": "https://example.org/"},
                ]
            return [{"title": "Fallback", "href": "https://fallback.org/"}]

    monkeypatch.setattr(sources, "DDGS", FakeDDGS)
    results = sources.search_web("urban trees", max_results=2)

    assert [result.url for result in results] == [
        "https://example.org/", "https://fallback.org/",
    ]
    assert calls == [
        (
            "urban trees",
            {"max_results": 7, "backend": "yahoo", "page": 1},
        ),
        ("urban trees", {"max_results": 4, "backend": "auto"}),
    ]


def test_yahoo_search_paginates_to_fill_search_candidates(monkeypatch):
    """Test that Yahoo pages are queried until the candidate cap is reached."""
    calls = []

    class FakeDDGS:
        def text(self, query, **kwargs):
            calls.append(kwargs)
            page = kwargs["page"]
            first_result = (page - 1) * 7 + 1
            return [
                {
                    "title": f"Result {number}",
                    "href": f"https://site{number}.org/page",
                }
                for number in range(first_result, first_result + 7)
            ]

    monkeypatch.setattr(sources, "DDGS", FakeDDGS)
    results = sources.search_ddgs("topic", max_results=15)

    assert len(results) == 15
    assert [call["page"] for call in calls] == [1, 2, 3]
    assert all(call["max_results"] == 7 for call in calls)


def test_noisy_html_keeps_article_paragraphs_only():
    """Test that boilerplate is removed and repeated paragraphs dropped."""
    html = build_article("Urban trees can cool neighbourhoods in summer heat.")
    assert sources.extract_paragraphs(html) == [
        "Urban trees can cool neighbourhoods in summer heat.",
        "Street trees lower surface temperatures by shading pavement.",
    ]


def test_body_fallback_when_no_article_or_main():
    """Test that body paragraphs are used without article or main."""
    html = (
        "<html><body><div><p>This page has paragraphs directly in the "
        "body element.</p></div></body></html>"
    )
    assert sources.extract_paragraphs(html) == [
        "This page has paragraphs directly in the body element.",
    ]


def test_timeout_on_one_page_keeps_others():
    """Test partial success: a timeout does not discard other pages."""
    session = FakeSession({
        "https://a.org/1": requests.Timeout(),
        "https://b.org/2": FakeResponse(text=build_article(
            "Urban trees provide shade that cools city streets in summer."
        )),
        "https://c.org/3": FakeResponse(text=build_article(
            "Parks with tall trees were cooler than nearby asphalt lots."
        )),
    })
    searcher = create_searcher(
        "https://a.org/1", "https://b.org/2", "https://c.org/3",
    )
    collection = sources.collect_sources(
        "urban trees", searcher, session=session, robots_allowed=allow_all,
    )
    assert [source.source_id for source in collection.sources] == ["S1", "S2"]
    assert [source.url for source in collection.sources] == [
        "https://b.org/2", "https://c.org/3",
    ]
    failed_outcome = collection.outcomes[0]
    assert failed_outcome.status == "failed"
    assert "Timed out" in failed_outcome.reason
    assert all("snippet" not in source.text for source in collection.sources)


def test_duplicate_pdf_and_restricted_pages_are_skipped():
    """Test that duplicates, PDFs, and restricted pages are not used."""
    same_html = build_article("Identical article text appears on two sites.")
    session = FakeSession({
        "https://a.org/1": FakeResponse(text=same_html),
        "https://b.org/2": FakeResponse(text=same_html),
        "https://c.org/3": FakeResponse(
            text="%PDF", content_type="application/pdf"
        ),
        "https://d.org/4": FakeResponse(status=403),
    })
    searcher = create_searcher(
        "https://a.org/1", "https://b.org/2", "https://c.org/3",
        "https://d.org/4", "https://e.org/report.pdf",
    )
    collection = sources.collect_sources(
        "article", searcher, session=session, robots_allowed=allow_all,
    )
    reasons = {outcome.url: outcome.reason for outcome in collection.outcomes}
    assert len(collection.sources) == 1
    assert "Duplicate" in reasons["https://b.org/2"]
    assert "PDF" in reasons["https://c.org/3"]
    assert "403" in reasons["https://d.org/4"]
    assert "PDF" in reasons["https://e.org/report.pdf"]


def test_attempts_more_results_until_five_pages_are_used():
    """Test that failures do not count toward the usable-page limit."""
    urls = [f"https://site{number}.org/page" for number in range(10)]
    pages = {
        url: (
            FakeResponse(status=403) if number < 3 else
            FakeResponse(text=build_article(
                f"Page {number} discusses urban trees and city cooling."
            ))
        )
        for number, url in enumerate(urls)
    }
    session = FakeSession(pages)
    collection = sources.collect_sources(
        "topic", create_searcher(*urls), session=session,
        robots_allowed=allow_all,
    )
    assert len(session.requested_urls) == 8
    assert [source.url for source in collection.sources] == urls[3:8]
    assert [outcome.status for outcome in collection.outcomes[:3]] == [
        "failed", "failed", "failed",
    ]
    assert [outcome.status for outcome in collection.outcomes[3:8]] == [
        "used",
    ] * 5
    assert [outcome.status for outcome in collection.outcomes[8:]] == [
        "not tried", "not tried",
    ]


def test_no_readable_pages_reports_reasons():
    """Test that unusable pages produce no sources but clear reasons."""
    javascript_html = (
        "<html><body><div id='root'></div>" + "<script></script>" * 6
    )
    session = FakeSession({
        "https://a.org/1": FakeResponse(text=javascript_html),
        "https://b.org/2": FakeResponse(
            text="{}", content_type="application/json"
        ),
    })
    collection = sources.collect_sources(
        "topic", create_searcher("https://a.org/1", "https://b.org/2"),
        session=session, robots_allowed=allow_all,
    )
    reasons = [outcome.reason for outcome in collection.outcomes]
    assert collection.sources == []
    assert "JavaScript" in reasons[0]
    assert "Not an HTML page" in reasons[1]


def test_robots_txt_disallow_is_respected():
    """Test that pages disallowed by robots.txt are never requested."""
    page_url = "https://a.org/private/page"
    session = FakeSession({
        "https://a.org/robots.txt": FakeResponse(
            text="User-agent: *\nDisallow: /private",
            content_type="text/plain",
        ),
        page_url: FakeResponse(text=build_article("Never fetched text here.")),
    })
    collection = sources.collect_sources(
        "topic", create_searcher(page_url), session=session,
    )
    assert collection.sources == []
    assert "robots.txt" in collection.outcomes[0].reason
    assert page_url not in session.requested_urls


def test_oversized_page_rejected():
    """Test that pages over the size limit are rejected."""
    session = FakeSession({
        "https://a.org/": FakeResponse(text="<p>" + "a" * 5000 + "</p>"),
    })
    with pytest.raises(sources.FetchError, match="size limit"):
        sources.fetch_html("https://a.org/", session, max_bytes=1000)
