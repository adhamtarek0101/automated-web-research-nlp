# Research pipeline package used by the Streamlit app in app.py.
#
# The package is split into three modules that run in order:
#   sources.py   searches DuckDuckGo, respects robots.txt, downloads public
#                HTML pages and extracts clean paragraphs with stable IDs.
#   analysis.py  ranks pages against the topic, selects verbatim sentences
#                with TextRank, extracts keywords and compares sources.
#   report.py    builds one report record and renders it as Markdown and PDF.
#
# The modules can also be used directly from Python, for example:
#     from research.sources import collect_sources
#     from research.analysis import analyze_sources
#     from research.report import build_report, render_markdown
