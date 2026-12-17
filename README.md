# Automated Web Research & NLP Intelligence System

A local Streamlit app that researches a topic on the public web and produces a
cited, extractive report. Enter a topic, review which pages were read, and
download the report as Markdown or PDF.

Everything runs on a normal laptop CPU with Python 3.11 and pip packages. There
are no GPUs, downloaded models, API keys, paid services, databases, or browser
drivers. Every statement in the report is quoted verbatim from a cited
page.

## Setup

Run these from the project root on macOS or Linux with Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

Open the local URL that Streamlit prints (usually <http://localhost:8501>).

## Usage

1. Type a topic such as `urban trees and summer temperatures`.
2. Click **Research**. The app searches DuckDuckGo once and tries up to five
   pages one at a time.
3. Review the **Search results and extraction status** table. It shows why
   each page was used, skipped, or failed.
4. Read the report, or use the **Analysis** and **Source text** tabs to check
   the evidence.
5. Click **Download Markdown** or **Download PDF**. Downloads reuse the
   completed report and do not search again.

Live research needs internet access. Analysis and tests run offline.

## How it works

```text
app.py                 Streamlit form, run coordination, results and downloads
research/
    sources.py         Search, robots.txt, fetch, clean, and source metadata
    analysis.py        Ranking, sentence selection, keywords, and comparison
    report.py          One report record rendered to Markdown and PDF
tests/                 Offline tests with mocked search and HTTP
examples/research.md   Cited report from a real run
```

1. **Sources** (`research/sources.py`). Searches DuckDuckGo through `ddgs`
   (up to 10 results) and removes duplicate URLs. Then it tries the first five
   public HTTP(S) pages. It respects `robots.txt` and checks status, content
   type, and response size, with timeouts. Pages are parsed with
   BeautifulSoup's `html.parser`, with scripts, navigation, headers, footers,
   and sidebars removed. Text comes from `article`/`main` paragraphs, falling
   back to body paragraphs. Each usable page gets a stable ID (`S1`, `S2`, ...).
   Search snippets are never used as evidence.
2. **Analysis** (`research/analysis.py`).
   - Pages are ranked by TF-IDF cosine similarity and BM25. The two orders are
     combined by average rank position, with ties broken by search order.
   - Up to 40 topic-relevant sentences per page go into a similarity graph.
     NetworkX PageRank (TextRank) scores them. If the graph has no edges, topic
     relevance is used instead, and the report says so.
   - Up to 3 summary sentences and 5 findings are chosen, preferring different
     sources and skipping near-duplicates.
   - TF-IDF unigrams and bigrams become keywords. A phrase counts as
     *recurring* only when it appears on at least two pages.
3. **Comparison**. A pandas table lists each page's rank, shared phrases, and
   top statement. A simple heuristic flags similar sentences from different
   pages that share a subject phrase and the same explicit year and unit but
   give different values. These appear under **Potential differences - review
   in context**. This is not fact verification.
4. **Report** (`research/report.py`). One `Report` record drives the screen,
   the Markdown export, and the ReportLab PDF. Every statement has a clickable
   source ID. Webpage text is escaped before rendering.

## Limits

- Only English, static HTML pages. PDFs, login walls, paywalls, and
  JavaScript-only pages are skipped with a reason. Access restrictions are
  never bypassed.
- One search and at most five pages per run, kept only in memory.
- Keyword statistics cannot judge source quality, sarcasm, or paraphrase.
- The difference check can miss disagreements or flag compatible claims. A
  lack of flags does not mean the sources agree.
- Search results change over time, so the same topic can give different
  reports.

## Troubleshooting

| Problem | What to try |
|---|---|
| "The web search could not be completed" | Check your connection. DuckDuckGo may rate-limit repeated searches; wait a minute and retry. |
| "The search worked but returned no results" | Use a broader or differently worded topic. |
| "None of the pages could be read" | The status table lists each reason (timeouts, robots.txt, PDFs, JavaScript pages). Try a different topic wording. |
| No findings shown | The pages did not contain the topic terms. Rephrase the topic with common words. |
| `ModuleNotFoundError` | Activate the virtual environment and reinstall with `python -m pip install -r requirements.txt`. |
| Port 8501 in use | `python -m streamlit run app.py --server.port 8502` |

## Example output

See [examples/research.md](examples/research.md) for a report generated from a
live run. It includes its retrieval date; live results will differ.

## License

MIT. See [LICENSE](LICENSE).
