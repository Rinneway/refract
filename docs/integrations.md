# Integrations

Install from a clone with `uv sync --all-extras`, or install from Git with `pip install "refract-agent[api,mcp,pdf] @ git+https://github.com/Rinneway/refract"`. With uv, prefix the `refract` CLI commands below with `uv run`.

| Interface | Extra | Start |
| --- | --- | --- |
| Python API | — | `from refract import Refract` |
| CLI | — | `refract --help` |
| REST API + SSE | `api` | `refract serve --port 15342` |
| MCP server | `mcp` | `refract mcp` |
| PDF research | `pdf` | put PDFs into `knowledge/docs/` |
| Docker | — | `docker build -t refract . && docker run --rm -p 15342:8000 refract` (demo) |

## Python

```python
from datetime import datetime

from refract import Refract, AgentConfig, ablation
from refract.render import insight_markdown, trace_markdown

rf = Refract.from_dir("examples/demo")  # settings from .env / refract.toml

# an event from the store, or any text
run = rf.analyze("demo_grain_farm", "ev_wheat_en", role="cfo", language="en")
event = rf.news_from_text("Порты Азовского моря закрыты из-за шторма", "…", publisher="Пресс-служба порта")
run2 = rf.analyze("demo_grain_farm", event, language="ru")

print(insight_markdown(run.insight, rf.settings.institution))
print(trace_markdown(run.trace))

# follow-up
reply = rf.chat(run.insight.insight_id, "How exposed are we to freight costs?").response

# which stored news concern the subject, strongest links first (code; untagged news is tagged once by the model)
feed = rf.feed("demo_grain_farm", top=5, since=datetime(2026, 10, 1))
for item in feed.items:
    print(item.relevance, item.impact_ceiling.value, item.title, item.links[0])

# the strongest news, each explained by the agent and cut to a paragraph by code (one agent run per item)
brief = rf.brief("demo_grain_farm", top=3)

# components off, e.g. for a quick draft without the review
quick = rf.analyze("demo_grain_farm", "ev_wheat_en", config=ablation("no_verifier"))

# persistence
path = rf.save_run(run, "runs/")
again = rf.load_run(path)
```

Without a model: `Refract.demo()` replays recorded answers of real models (`refract.demo.Replay`); a pair without a recording, a pasted text or `chat` raises `DemoError`, which the REST API returns as 409 and `/health` reports `"demo": true`.

Lower level: `Agent(llm, store, config=AgentConfig(...), settings=..., policy=..., impact_policy=..., on_progress=fn)`, `ChatAgent`, `DataStore`, `LLMClient`, `ScriptedLLM`.

## CLI

The full reference — every command and option, the interactive console, environment variables, exit codes and notes for Windows, macOS and Linux — is in [cli.md](cli.md). In short:

```text
refract shell [--demo] [--profile ID] [--lang ru|en] [--script FILE]   interactive console
refract demo [rate|injection|dollar] | --list | --record FILE         without a model / new recordings
refract profiles | events                                             what is in the data folder
refract analyze --profile ID (--event ID | --title T --text X) …       one insight
refract chat --run FILE --q "…"                                       follow-up questions about a saved run
refract feed --profile ID [--analyze K]                               news ranked for the subject
refract brief --profile ID [--top 3]                                  the strongest news, a paragraph each
refract news fetch --feeds FILE --data DIR                            RSS / Atom → events
refract theses --docs DIR --out FILE                                  verified theses from research
refract eval pairs|run|judge|label|relevance|report|check …           experiments, see evaluation.md
refract serve | mcp                                                   REST API · MCP server
refract check | models | schemas                                      endpoint check · models · JSON Schemas
```

`--demo` (on `analyze`, `feed`, `brief`, `shell`, `serve`, `mcp`) runs without a model; `--data DIR` points to your own data folder.

## REST API

The examples use `http://localhost:15342`. Open `/docs` for the interactive UI or use `/openapi.json` to generate clients. Run `refract schemas --out docs/schemas` to export [JSON Schema files](schemas/) without a running server.

| Method | Path | Body / result |
| --- | --- | --- |
| GET | `/health` | `{status, version, language, llm_configured, demo, data_problems}` |
| GET | `/profiles` · `/profiles/{id}` | `ProfileSummary[]` · `Profile` |
| GET | `/profiles/{id}/feed?top=10&since=…&tag=true&all=false&language=…` | `Feed`: stored news ranked for the subject |
| POST | `/profiles/{id}/brief?top=3&since=…&role=…&language=…` | `Brief`: the strongest news explained (synchronous, one agent run per item) |
| GET | `/events?limit=50` · `/events/{id}` | `EventSummary[]` · `NewsEvent` |
| POST | `/events` | [NewsIn](schemas/news_in.schema.json) → `NewsEvent` |
| POST | `/insights` | [InsightRequest](schemas/insight_request.schema.json) → [JobOut](schemas/job_out.schema.json) by default or `Insight` with `?wait=true` |
| GET | `/jobs/{job_id}` | `InsightProgress`: status and steps |
| GET | `/jobs/{job_id}/stream` | `text/event-stream` with step events, `finished` and [closed](schemas/job_closed.schema.json) |
| GET | `/insights/{id}` · `/trace` · `/markdown` | `Insight` · `Trace` · Markdown |
| POST | `/insights/{id}/chat` | [ChatIn](schemas/chat_in.schema.json) → `ChatResponse`. The path supplies the insight ID. |

### Upgrading from 0.3

Existing routes and HTTP 200 success codes remain unchanged. Request bodies reject unknown fields and trim whitespace before checking length. Send a non-empty `profile_id` and exactly one non-null source, either an existing `event_id` or `news` with a title (3–300 characters) and text (20–20,000 characters). A timestamp without an offset is interpreted as UTC. Use `language` for the output and `news.language` for the article. The role and ablation must be listed in [the request schema](schemas/insight_request.schema.json). Demo mode uses the recorded role and language, including the initial progress snapshot.

For handled errors, branch on HTTP status and the `code` in [ApiError](schemas/api_error.schema.json). `detail` contains a message or a list of validation issues with `loc`, `msg` and `type`. A missing source now returns 422. A well-formed request for an unknown event still returns 404.

| HTTP | Code | When |
| --- | --- | --- |
| 401 | `unauthorized` | Missing or invalid bearer token when required |
| 404 | `not_found` | Unknown profile, event, job or insight |
| 405 | `method_not_allowed` | Unsupported method for the route |
| 409 | `demo_unavailable` | The requested analysis or chat has no demo recording |
| 409 | `event_store_full` | No space for another distinct `POST /events` article |
| 422 | `invalid_request` | Invalid body, parameter or stream cursor |
| 502 | `analysis_failed` | A synchronous analysis failed, returned no validated insight or the model was unavailable |
| 503 | `server_busy` | No free analysis slot or the job worker could not start |

### Capacity and retention

In 0.5, `POST /insights` (both modes), chat, briefs and feeds with `tag=true` share a per-app limit. A `503 server_busy` response creates no job. Wait at least the `Retry-After` value in seconds (currently 2) before a bounded retry. Polling, stream replay and `feed?tag=false` do not need a slot.

Send a one-off article in `POST /insights` as `news`. It stays in the analysis context for follow-up questions and does not enter the shared feed. To make an article reusable, first submit it to `POST /events` and use the returned `event_id`. Repeating the same title and text returns the stored event with its original metadata and tags, even at capacity. Data directory events do not consume the additional event budget. A full store requires a capacity or workflow change. Retrying the same new article will still return 409.

Read optional product and trade flags as [unknown when omitted](data-model.md#profile). In particular, avoid filling missing flags with `false` before sending a profile to a downstream system.

### Tracking a job

The default response has `job_id`, `status: "processing"` and `insight_id: null`. Poll `/jobs/{job_id}` for `processing`, `ready` or `failed`, or subscribe to its stream. On success, fetch `/insights/{insight_id}`. On failure, read `error`. Analysis variants that produce an unvalidated draft can be inspected locally with `refract eval`.

```powershell
$body = @{ profile_id = 'demo_coffee_ip'; event_id = 'ev_sme_loans_ru'; role = 'entrepreneur' } | ConvertTo-Json
$job = Invoke-RestMethod -Method Post -Uri 'http://localhost:15342/insights' -ContentType 'application/json' -Body $body
curl.exe -N "http://localhost:15342/jobs/$($job.job_id)/stream"
```

Each connection starts at the first event unless it supplies `Last-Event-ID`. IDs start at 1 for each job. To resume, send the last ID you processed, for example `curl.exe -N -H "Last-Event-ID: 2" "http://localhost:15342/jobs/$($job.job_id)/stream"`. The server sends only later events. A cursor at `closed` returns 204. A negative, malformed or future ID returns 422. A fresh reader can replay the entire stream while the job remains in memory.

```javascript
const es = new EventSource(`/jobs/${jobId}/stream`);
es.addEventListener("started", (e) => show(JSON.parse(e.data).label));
es.addEventListener("closed", (e) => {
  es.close();
  const { insight_id, error } = JSON.parse(e.data);
  if (error) show(error);
  else load(insight_id);
});
```

With `REFRACT_API_TOKEN` set, application routes require `Authorization: Bearer <token>`. `/health` and the FastAPI documentation routes remain public. For browser streaming with authentication, use a streaming `fetch` request that sends the header, or route `EventSource` through an authenticated proxy.

The app retains all active jobs and, by default, the last 1000 completed jobs. The newest 500 runs have separate storage, so a retained job may point to an expired insight. Expired items return 404. Restarting clears both stores. Save runs with the Python API for longer retention.

## MCP

```json
{
  "mcpServers": {
    "refract": {
      "command": "refract",
      "args": ["mcp", "--data", "/absolute/path/to/data"],
      "env": {
        "LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "LLM_API_KEY": "…",
        "REFRACT_MODEL": "…",
        "REFRACT_VERIFIER_MODEL": "…"
      }
    }
  }
}
```

Without a model: `"args": ["mcp", "--demo"]` — `analyze_news` replays recorded answers for the demo pairs (`refract demo --list`); other pairs, pasted texts and `ask_followup` return a message saying what needs a model.

With uv instead of a global install: `"command": "uv", "args": ["--directory", "/path/to/refract", "run", "refract", "mcp"]`.

| Tool | Arguments | Returns |
| --- | --- | --- |
| `list_profiles` | — | ids, kinds and summaries |
| `get_profile` | `profile_id` | the profile as JSON |
| `news_feed` | `profile_id`, `top`, `since` | the news that concern the subject, strongest links first, with the reasons |
| `news_brief` | `profile_id`, `top` | the strongest news explained by the agent, a paragraph each |
| `list_events` | `limit` | latest events |
| `analyze_news` | `profile_id`, `event_id` or `title` + `text`, `role`, `language`, `publisher`, `url` | the insight in Markdown with its `insight_id` |
| `ask_followup` | `insight_id`, `question` | the answer with origins and sources |
| `get_trace` | `insight_id` | the trace table |
| `search_research` | `query`, `limit` | research excerpts as JSON |

Works with the `mcp` SDK 1.x (`FastMCP`) and 2.x (`MCPServer`).

## News feeds

```json
[{"name": "Bank of England — news", "url": "https://www.bankofengland.co.uk/rss/news", "language": "en"}]
```

`refract news fetch --feeds feeds.json --data my_data` writes `my_data/events/rss_<timestamp>.json` with the news that is not stored yet (articles whose URL is already in `my_data/events/` are left out, so run it as often as you like). Articles with similar titles within 48 hours become one event with several articles. Feeds in any encoding the document declares (many Russian feeds are windows-1251) or only the HTTP header names are read correctly; for Atom, the article link is taken, not the comments. Only titles, links, dates and the feeds' own summaries are stored; if you have the right to use full texts, put them into `NewsArticle.text` yourself. The URLs in `examples/feeds.example.json` are examples — check them before relying on them.

## Your own data

1. Write profiles as `profiles/<id>.json` (`refract schemas` gives the JSON Schema; `examples/demo/profiles/` has six examples of all kinds).
2. Put research documents into `knowledge/docs/` and run `refract theses --docs knowledge/docs --out knowledge/theses.json`; review the result — only theses whose quote is verbatim on the page are kept.
3. Add events from feeds, from your own pipeline (`NewsEvent` JSON) or as text through any interface.
4. Set `[institution]` and, if needed, your own `[policies]`.

Files may be saved as UTF-8 with or without a byte-order mark (Windows Notepad adds one); research texts may also be in Windows-1251. A file or an object that does not load — broken JSON, a profile that fails its schema, a damaged PDF — is skipped with a note that names the file and the reason: the CLI prints the notes, `GET /health` lists them in `data_problems`, Python has them in `rf.store.problems`. A repeated id is reported too; the last object wins.
