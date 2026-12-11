# v1.7 — Trend database concurrency
- Serialize database writes in the worker, isolate retrieval failures, close connections, and configure WAL only when needed.

# v1.5 — System language
- Persistent browser language selector; localized AI analysis and chat, explicit source/output language metadata and extractive summary translation fallback.

# v1.4 — Multilingual chat fix

- Enforce an English `answer` JSON key using Ollama structured outputs.
- Validate nonempty string answers and retry malformed responses once.
- Respond in the question language unless another language is requested.

# v0.6 — Bundled local Ollama

- Compose-managed Ollama and automatic Qwen model initialization with persistent storage.
- Internal service DNS; no external Ollama dependency or published API port.
- Optional NVIDIA GPU override; CPU-compatible default.
- Existing article volumes, dashboard and notebook retained.
- First startup requires internet; weights not included in ZIP.

# v0.5

- Removed both requested visible dashboard notes; raw JSON unchanged.
- Added optional shared Docker network configuration and Ollama troubleshooting instructions.
- No live deployment or connectivity verification.

# v0.4 — Hybrid intelligence

- Removed historical topic weights from individual web analyses; classifier remains BBC-trained.
- Added Ollama JSON article insights and grounded chat, KeyBERT, and experimental imported-corpus LDA/NMF and optional BERTopic.
- Preserved notebook and port 9000. Publication-date trends and publisher retrieval improvements are deferred.

# Version history

## Midterm
Original NewsBot notebook and BBC datasets, preserved in this package.

## v0.1
Initial modular engine, seven-section standalone academic notebook, BBC classification evaluation, LDA/NMF, optional NLP model integrations, basic Flask interface and Docker configuration. Core tests passed; full integration pending.

## v0.2
- Fetch and extract public article URLs before analysis.
- Persist imported articles separately from BBC training data; search and chat use imported articles only.
- Fix NumPy diagonal call in summarizer and academic notebook.
- Host port 9000, container port 8080.

## v0.3
- Responsive visual results dashboard for all existing actions.
- Collapsed complete JSON response with copy/download.
- Friendly publisher 403 message; retrieval backend unchanged.
- Preserve port 9000 and academic notebook.

## v0.7 — Compact article dashboard

AI-generated summary is primary; extractive summary is collapsed when AI succeeds and explicitly labeled as fallback otherwise. Four compact NLP panels show classification, sentiment, top five keywords and six entity entries; remaining keywords and all entities are expandable. Semantic keyphrases are collapsed by default. Bundled Ollama, port 9000 and the standalone notebook are unchanged.


## v0.8 — Dashboard layout refinement

- Four overview cards: Category with confidence and probability dropdown, Sentiment with breakdown dropdown, Named entities with entity and keyword dropdowns, and Language.
- Article themes precede the AI-first summary and AI article insights.
- Backend, bundled Ollama, port 9000, notebook and raw JSON unchanged.

## v0.9
- Article-scoped conversational chat, cached browser views, context themes and thinking indicator. Removed batch and corpus topic controls from the dashboard.

## v1.0
- Added BBC, Fox News, Al Jazeera and NHK headline dropdowns with per-story analysis, refresh and 15-minute caching.
- Preserved v0.9 conversational dashboard and standalone notebooks.


## v1.1 — Expanded news sources

Added La Jornada (Spanish), Axios, Jacobin and Reddit r/politics (community posts, hot ordering). Eight collapsed tiles in two desktop rows. Each uses the existing three-entry feed workflow and independent error handling. Reddit links lead to discussion pages; analysis of linked publisher articles requires their original URL. Live feed and article retrieval not verified.

## v1.2 — Publisher replacements

Replaced La Jornada with Aristegui Noticias (Spanish, https://editorial.aristeguinoticias.com/feed/) and r/politics with Breitbart (https://www.breitbart.com/feed/). Existing eight-tile layout and three-headline limit retained. Live feed and full article retrieval remain unverified.

## v1.3 — NHK retrieval fix

- Upgrade known NHK HTTP article links to HTTPS, including redirects.
- Increase connection/read timeouts to 8/35 seconds and allow one retry on transient connection or gateway failures.
- Accept substantial Japanese text without requiring whitespace-delimited words.
- Return actionable timeout/connection errors; retain public URL checks and manual paste fallback.
- Live NHK retrieval not verified.

## v1.6
- Background RSS corpus collection, persistent dated storage and deduplication.
- Evaluated LDA/NMF topic selection, cross-model matching and Qwen labels with fallback.
- Collapsible Trending Topics dashboard, date windows, related articles and diagnostics.
- Remove web BERTopic dependency and implementation; preserve academic notebooks.
