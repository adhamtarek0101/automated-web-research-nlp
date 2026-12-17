# Source collection stage: search, fetch, clean, and keep page metadata.
#
# Given a research topic, this module performs one public web search through
# the ddgs package's Yahoo provider, keeps up to twenty results,
# and removes duplicate URLs (ignoring fragments, host case, and trailing
# slashes).
# It then tries results in order until five usable pages are collected or
# the results are exhausted.
#
# For every page it:
#   - checks the site's robots.txt and skips disallowed pages,
#   - downloads with connect/read timeouts and a response size limit,
#   - rejects non-200 responses, restricted pages (401/403/451), PDFs, and
#     any content type that is not HTML,
#   - parses the HTML with BeautifulSoup's built-in html.parser, removes
#     scripts, styles, navigation, headers, footers and sidebars, and prefers
#     paragraphs inside <article> or <main> before falling back to <body>,
#   - normalises whitespace, drops repeated paragraphs, and skips pages that
#     are empty, not in English, JavaScript-only, or duplicates of another.
#
# Each failure is recorded per URL with a readable reason and never stops the
# remaining pages. Usable pages receive stable IDs (S1, S2, ...) together
# with their title, original URL, retrieval time and cleaned paragraphs.
# Search snippets are never used as page evidence. A provider failure raises
# SearchError, which is kept separate from a search that returns no results.
#
# Usage:
#     from research.sources import collect_sources
#     collection = collect_sources("urban trees and summer temperatures")
#     for source in collection.sources:
#         print(source.source_id, source.title, source.url)
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable, Iterable, Protocol
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

USER_AGENT = "LocalResearchAssistant/1.0 (educational, low-volume)"
MAX_SEARCH_RESULTS = 20
YAHOO_RESULTS_PER_PAGE = 7
MAX_PAGES = 5
CONNECT_TIMEOUT_SECONDS = 5
READ_TIMEOUT_SECONDS = 15
REQUEST_TIMEOUT = (CONNECT_TIMEOUT_SECONDS, READ_TIMEOUT_SECONDS)
MAX_BYTES = 3 * 1024 * 1024
MIN_PARAGRAPH_CHARS = 40
MIN_PAGE_CHARS = 100
REMOVED_TAGS = (
    "script", "style", "noscript", "template", "nav", "header", "footer",
    "aside", "form", "iframe", "svg", "button",
)
REMOVED_ROLES = (
    "navigation", "banner", "contentinfo", "complementary", "search",
)
PROTECTED_TAGS = ("html", "body", "article", "main", "p")
BOILERPLATE_PATTERN = re.compile(
    r"(^|[\s_-])(sidebar|side-bar|nav|navbar|menu|breadcrumbs?|cookie|"
    r"footer|header|related|share|social|newsletter|advert|ads|promo)"
    r"([\s_-]|$)",
    re.I,
)
HTML_TYPES = ("text/html", "application/xhtml+xml")
RESTRICTED_STATUSES = (401, 402, 403, 407, 451)


class SearchError(Exception):
    """Signal that the search provider failed instead of returning results."""


class FetchError(Exception):
    """Signal that a page could not be used, with a user-facing reason."""


@dataclass(frozen=True)
class SearchResult:
    """Store one unique search result in its original search order."""

    rank: int
    title: str
    url: str


@dataclass
class FetchOutcome:
    """Record whether a search result was used, skipped, or failed."""

    rank: int
    title: str
    url: str
    status: str
    reason: str = ""
    source_id: str | None = None


@dataclass
class Source:
    """Store one usable page with its cleaned paragraphs and metadata."""

    source_id: str
    title: str
    url: str
    retrieved_at: str
    paragraphs: list[str]
    search_rank: int

    @property
    def text(self) -> str:
        """Join the cleaned paragraphs into one text block.

        Returns:
            The paragraphs separated by blank lines.
        """
        return "\n\n".join(self.paragraphs)


@dataclass
class SourceCollection:
    """Group the topic, search results, outcomes, and usable sources."""

    topic: str
    results: list[SearchResult] = field(default_factory=list)
    outcomes: list[FetchOutcome] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)


class HttpSession(Protocol):
    """Describe the subset of ``requests.Session`` used by this module."""

    def get(self, url: str, **kwargs):
        """Send a GET request.

        Args:
            url: Address to request.
            **kwargs: Options forwarded to the HTTP client.
        """


Searcher = Callable[[str, int], Iterable[dict]]
ProgressCallback = Callable[[str], None]


def clean_topic(topic: str | None) -> str:
    """Collapse whitespace in the topic and reject blank input.

    Args:
        topic: Raw topic text entered by the user.

    Returns:
        The trimmed topic.

    Raises:
        ValueError: If the topic is empty after trimming.
    """
    cleaned_topic = re.sub(r"\s+", " ", topic or "").strip()
    if not cleaned_topic:
        raise ValueError("Please enter a research topic.")
    return cleaned_topic


def normalize_url(url: str) -> str:
    """Build a duplicate-matching key without fragment or trailing slash.

    Args:
        url: Original result URL.

    Returns:
        The normalized URL used only for comparison.
    """
    url_parts = urlsplit(url.strip())
    path = url_parts.path.rstrip("/") or "/"
    return urlunsplit((
        url_parts.scheme.lower(), url_parts.netloc.lower(), path,
        url_parts.query, "",
    ))


def check_public_http_url(url: str) -> bool:
    """Check that a URL is an ordinary public HTTP(S) address.

    Args:
        url: Address to check.

    Returns:
        True when the scheme is HTTP(S) and the host is a public name.
    """
    url_parts = urlsplit(url)
    host = (url_parts.hostname or "").lower()
    if url_parts.scheme not in ("http", "https") or not host:
        return False
    local_suffixes = (".local", ".localhost", ".internal")
    if host == "localhost" or host.endswith(local_suffixes):
        return False
    return not (re.fullmatch(r"[\d.]+", host) or ":" in host)


def search_ddgs(query: str, max_results: int) -> list[dict]:
    """Search Yahoo pages first, then fall back to automatic provider search.

    Args:
        query: Search query.
        max_results: Maximum number of results to request.

    Returns:
        Raw result dictionaries with ``title`` and ``href`` keys.
    """
    ddgs = DDGS()
    yahoo_error: Exception | None = None
    usable_yahoo_results: list[dict] = []
    page_count = (
        max_results + YAHOO_RESULTS_PER_PAGE - 1
    ) // YAHOO_RESULTS_PER_PAGE
    for page in range(1, page_count + 1):
        try:
            page_results = list(ddgs.text(
                query, max_results=YAHOO_RESULTS_PER_PAGE,
                backend="yahoo", page=page,
            ) or [])
        except Exception as error:
            yahoo_error = error
            break
        if not page_results:
            break
        usable_yahoo_results.extend(
            result for result in page_results
            if check_public_http_url(
                (result.get("href") or result.get("url") or "").strip()
            )
        )
        if len(usable_yahoo_results) >= max_results:
            return usable_yahoo_results[:max_results]
    try:
        fallback_results = list(ddgs.text(
            query, max_results=max_results * 2, backend="auto",
        ) or [])
    except Exception as error:
        if usable_yahoo_results:
            return usable_yahoo_results
        if yahoo_error:
            raise error from yahoo_error
        raise
    return usable_yahoo_results + fallback_results


def search_web(
    topic: str,
    searcher: Searcher | None = None,
    max_results: int = MAX_SEARCH_RESULTS,
) -> list[SearchResult]:
    """Search once and return unique results in search order.

    Args:
        topic: Cleaned research topic.
        searcher: Optional search function, used to mock the provider.
        max_results: Maximum number of results to keep.

    Returns:
        Unique search results, possibly empty.

    Raises:
        SearchError: If the provider fails or refuses the request.
    """
    searcher = searcher or search_ddgs
    try:
        raw_results = list(searcher(topic, max_results))
    except Exception as error:
        message = str(error)
        # Some ddgs versions raise instead of returning an empty list.
        if "no results" in message.lower():
            return []
        raise SearchError(
            "The search provider could not be reached or refused the "
            f"request: {message}"
        ) from error
    unique_results: list[SearchResult] = []
    seen_keys: set[str] = set()
    # Keep the first occurrence of each URL, ignoring fragments.
    for raw_result in raw_results:
        url = (raw_result.get("href") or raw_result.get("url") or "").strip()
        url_parts = urlsplit(url)
        if (
            url_parts.scheme.lower() not in ("http", "https")
            or not url_parts.netloc
        ):
            continue
        key = normalize_url(url) if url else ""
        if not url or key in seen_keys:
            continue
        seen_keys.add(key)
        title = re.sub(r"\s+", " ", raw_result.get("title") or "").strip()
        unique_results.append(SearchResult(
            rank=len(unique_results) + 1, title=title or url, url=url,
        ))
        if len(unique_results) >= max_results:
            break
    return unique_results


class RobotsChecker:
    """Cache robots.txt rules per host and check crawl permission."""

    def __init__(self, session: HttpSession, user_agent: str = USER_AGENT):
        """Initialize the checker.

        Args:
            session: HTTP session used to download robots.txt.
            user_agent: User agent matched against robots rules.
        """
        self.session = session
        self.user_agent = user_agent
        self.rules_by_host: dict[str, RobotFileParser | None] = {}

    def check_allowed(self, url: str) -> bool:
        """Check whether the site's robots.txt allows fetching a URL.

        Args:
            url: Page address to check.

        Returns:
            True when fetching is allowed or no rules are available.
        """
        url_parts = urlsplit(url)
        host_root = f"{url_parts.scheme}://{url_parts.netloc}"
        if host_root not in self.rules_by_host:
            self.rules_by_host[host_root] = self.load_rules(
                host_root + "/robots.txt"
            )
        rules = self.rules_by_host[host_root]
        return rules is None or rules.can_fetch(self.user_agent, url)

    def load_rules(self, robots_url: str) -> RobotFileParser | None:
        """Download and parse robots.txt.

        Args:
            robots_url: Address of the robots.txt file.

        Returns:
            Parsed rules, or None when robots.txt is unreachable.
        """
        rules = RobotFileParser(robots_url)
        try:
            response = self.session.get(
                robots_url, timeout=REQUEST_TIMEOUT,
                headers={"User-Agent": self.user_agent},
            )
        except requests.RequestException:
            return None
        if response.status_code in (401, 403):
            rules.disallow_all = True
        elif response.status_code >= 400:
            rules.allow_all = True
        else:
            rules.parse(response.text.splitlines())
        return rules


def validate_response(response, url: str, max_bytes: int) -> None:
    """Validate status, final address, content type, and declared size.

    Args:
        response: HTTP response to inspect.
        url: Requested address, used when the response has no URL.
        max_bytes: Maximum accepted page size.

    Raises:
        FetchError: If the response cannot be used as an HTML page.
    """
    status = response.status_code
    if status in RESTRICTED_STATUSES:
        raise FetchError(f"Access restricted (HTTP {status}); not bypassed.")
    if status != 200:
        raise FetchError(f"HTTP status {status}.")
    if not check_public_http_url(getattr(response, "url", None) or url):
        raise FetchError("Redirected to a non-public address.")
    content_type = response.headers.get("Content-Type") or ""
    content_type = content_type.split(";")[0].strip().lower()
    if content_type == "application/pdf":
        raise FetchError("PDF documents are not supported.")
    if content_type not in HTML_TYPES:
        raise FetchError(
            f"Not an HTML page (content type '{content_type or 'unknown'}')."
        )
    declared_size = str(response.headers.get("Content-Length") or "")
    if declared_size.isdigit() and int(declared_size) > max_bytes:
        raise FetchError("Page is larger than the size limit.")


def read_limited_body(response, max_bytes: int) -> bytes:
    """Read the response body while enforcing the size limit.

    Args:
        response: Streaming HTTP response.
        max_bytes: Maximum accepted page size.

    Returns:
        The raw page bytes.

    Raises:
        FetchError: If the page is too large or the download fails.
    """
    body_chunks: list[bytes] = []
    total_bytes = 0
    try:
        # Stop downloading as soon as the size limit is exceeded.
        for body_chunk in response.iter_content(chunk_size=65536):
            total_bytes += len(body_chunk)
            if total_bytes > max_bytes:
                raise FetchError("Page is larger than the size limit.")
            body_chunks.append(body_chunk)
    except requests.Timeout as error:
        raise FetchError("Timed out while reading the page.") from error
    except requests.RequestException as error:
        raise FetchError(
            f"Download interrupted ({type(error).__name__})."
        ) from error
    return b"".join(body_chunks)


def decode_body(body: bytes, encoding: str | None) -> str:
    """Decode page bytes, correcting the requests Latin-1 default.

    Args:
        body: Raw page bytes.
        encoding: Encoding reported by the HTTP client.

    Returns:
        The decoded HTML text.
    """
    encoding = encoding or "utf-8"
    has_charset = b"charset" in body[:4096].lower()
    if encoding.lower() == "iso-8859-1" and not has_charset:
        encoding = "utf-8"
    try:
        return body.decode(encoding, errors="replace")
    except LookupError:
        return body.decode("utf-8", errors="replace")


def fetch_html(
    url: str,
    session: HttpSession,
    timeout: tuple[int, int] = REQUEST_TIMEOUT,
    max_bytes: int = MAX_BYTES,
) -> str:
    """Download one HTML page with timeout, status, and size checks.

    Args:
        url: Page address.
        session: HTTP session used for the request.
        timeout: Connect and read timeouts in seconds.
        max_bytes: Maximum accepted page size.

    Returns:
        The page HTML.

    Raises:
        FetchError: If the page cannot be downloaded or used.
    """
    request_headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en",
    }
    try:
        response = session.get(
            url, timeout=timeout, stream=True, allow_redirects=True,
            headers=request_headers,
        )
    except requests.Timeout as error:
        raise FetchError("Timed out while connecting or reading.") from error
    except requests.RequestException as error:
        raise FetchError(
            f"Connection failed ({type(error).__name__})."
        ) from error
    try:
        validate_response(response, url, max_bytes)
        body = read_limited_body(response, max_bytes)
        return decode_body(body, response.encoding)
    finally:
        close_response = getattr(response, "close", None)
        if close_response:
            close_response()


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces.

    Args:
        text: Text to normalize.

    Returns:
        The trimmed text.
    """
    return re.sub(r"\s+", " ", text).strip()


def remove_boilerplate(soup: BeautifulSoup) -> None:
    """Remove scripts, navigation, headers, footers, and sidebars in place.

    Args:
        soup: Parsed HTML document.
    """
    for tag in soup.find_all(REMOVED_TAGS):
        tag.decompose()
    # Remove landmark regions marked by ARIA roles.
    for tag in soup.find_all(attrs={"role": True}):
        role = str(tag.get("role", "")).lower()
        if not tag.decomposed and role in REMOVED_ROLES:
            tag.decompose()
    # Remove containers whose class or id marks them as boilerplate.
    for tag in soup.find_all(True):
        if tag.decomposed or tag.name in PROTECTED_TAGS:
            continue
        class_names = tag.get("class") or []
        marker = " ".join([*class_names, str(tag.get("id") or "")])
        if marker.strip() and BOILERPLATE_PATTERN.search(marker):
            tag.decompose()


def collect_container_paragraphs(containers) -> list[str]:
    """Collect unique readable paragraphs from HTML containers.

    Args:
        containers: Iterable of BeautifulSoup tags to search.

    Returns:
        Normalized paragraphs in document order without repeats.
    """
    paragraphs: list[str] = []
    seen_paragraphs: set[str] = set()
    # Keep paragraphs that are long enough and not already collected.
    for container in containers:
        for paragraph_tag in container.find_all("p"):
            paragraph = normalize_whitespace(paragraph_tag.get_text(" "))
            paragraph_key = paragraph.lower()
            is_short = len(paragraph) < MIN_PARAGRAPH_CHARS
            if is_short or " " not in paragraph:
                continue
            if paragraph_key in seen_paragraphs:
                continue
            seen_paragraphs.add(paragraph_key)
            paragraphs.append(paragraph)
    return paragraphs


def extract_paragraphs(html: str) -> list[str]:
    """Extract readable paragraphs, preferring article or main content.

    Args:
        html: Page HTML.

    Returns:
        Unique cleaned paragraphs, possibly empty.
    """
    soup = BeautifulSoup(html, "html.parser")
    remove_boilerplate(soup)
    for container_name in ("article", "main"):
        containers = soup.find_all(container_name)
        paragraphs = collect_container_paragraphs(containers)
        if paragraphs:
            return paragraphs
    return collect_container_paragraphs([soup.body or soup])


def detect_page_language(html: str) -> str:
    """Read the language declared on the html element.

    Args:
        html: Page HTML.

    Returns:
        The lowercase language code, or an empty string if undeclared.
    """
    language_match = re.search(
        r"<html[^>]*\blang\s*=\s*[\"']?([A-Za-z-]+)", html[:5000], re.I,
    )
    return language_match.group(1).lower() if language_match else ""


def detect_javascript_only(html: str) -> bool:
    """Detect pages that likely render their text with JavaScript.

    Args:
        html: Page HTML.

    Returns:
        True when the markup suggests a JavaScript-only page.
    """
    lowered_html = html.lower()
    markers = (
        "enable javascript", "requires javascript", 'id="root"',
        'id="__next"',
    )
    has_marker = any(marker in lowered_html for marker in markers)
    return has_marker or lowered_html.count("<script") >= 5


def extract_page_paragraphs(html: str) -> list[str]:
    """Extract paragraphs from an English page with enough readable text.

    Args:
        html: Page HTML.

    Returns:
        The cleaned paragraphs.

    Raises:
        FetchError: If the page is not English or has no readable text.
    """
    language = detect_page_language(html)
    if language and not language.startswith("en"):
        raise FetchError(
            f"Page language is '{language}'; only English pages are "
            "supported."
        )
    paragraphs = extract_paragraphs(html)
    if sum(len(paragraph) for paragraph in paragraphs) < MIN_PAGE_CHARS:
        if detect_javascript_only(html):
            raise FetchError(
                "No readable text; the page appears to need JavaScript."
            )
        raise FetchError("No readable article text found.")
    return paragraphs


def find_skip_reason(url: str) -> str:
    """Find a reason to skip a result before any request is made.

    Args:
        url: Result address.

    Returns:
        The skip reason, or an empty string if the URL can be tried.
    """
    if not check_public_http_url(url):
        return "Not a public HTTP(S) page."
    if urlsplit(url).path.lower().endswith(".pdf"):
        return "PDF documents are not supported."
    return ""


def create_timestamp() -> str:
    """Create the retrieval timestamp for a page.

    Returns:
        The current UTC time formatted for reports.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def collect_sources(
    topic: str,
    searcher: Searcher | None = None,
    session: HttpSession | None = None,
    robots_allowed: Callable[[str], bool] | None = None,
    max_pages: int = MAX_PAGES,
    progress: ProgressCallback | None = None,
) -> SourceCollection:
    """Search once and collect up to ``max_pages`` usable public pages.

    Args:
        topic: Research topic entered by the user.
        searcher: Optional search function, used to mock the provider.
        session: Optional HTTP session, used to mock requests.
        robots_allowed: Optional robots.txt permission check.
        max_pages: Maximum number of usable pages to collect.
        progress: Optional callback receiving status messages.

    Returns:
        The collection of results, outcomes, and usable sources.

    Raises:
        ValueError: If the topic is blank.
        SearchError: If the search provider fails.
    """
    topic = clean_topic(topic)
    session = session or requests.Session()
    robots_allowed = robots_allowed or RobotsChecker(session).check_allowed
    report_progress = progress or (lambda message: None)
    report_progress("Searching the web...")
    collection = SourceCollection(
        topic=topic, results=search_web(topic, searcher),
    )
    content_hashes: set[str] = set()
    # Try results sequentially, recording an outcome for every result.
    for search_result in collection.results:
        outcome = FetchOutcome(
            rank=search_result.rank, title=search_result.title,
            url=search_result.url, status="not tried",
        )
        collection.outcomes.append(outcome)
        if len(collection.sources) >= max_pages:
            outcome.reason = (
                f"Target reached ({max_pages} usable pages per run)."
            )
            continue
        skip_reason = find_skip_reason(search_result.url)
        if skip_reason:
            outcome.status, outcome.reason = "skipped", skip_reason
            continue
        report_progress(
            f"Trying result {search_result.rank} of "
            f"{len(collection.results)} ({len(collection.sources)} of "
            f"{max_pages} usable pages collected): {search_result.url}"
        )
        try:
            if not robots_allowed(search_result.url):
                raise FetchError("Disallowed by the site's robots.txt.")
            html = fetch_html(search_result.url, session)
            paragraphs = extract_page_paragraphs(html)
            joined_text = "\n".join(paragraphs).lower().encode()
            content_hash = hashlib.sha1(joined_text).hexdigest()
            if content_hash in content_hashes:
                raise FetchError("Duplicate of content already collected.")
            content_hashes.add(content_hash)
        except FetchError as error:
            outcome.status, outcome.reason = "failed", str(error)
            continue
        source_id = f"S{len(collection.sources) + 1}"
        collection.sources.append(Source(
            source_id=source_id, title=search_result.title,
            url=search_result.url, retrieved_at=create_timestamp(),
            paragraphs=paragraphs, search_rank=search_result.rank,
        ))
        outcome.status, outcome.source_id = "used", source_id
        outcome.reason = f"{len(paragraphs)} paragraphs extracted."
    return collection
