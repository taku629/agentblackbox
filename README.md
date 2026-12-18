# 🔲 AgentBlackBox

**A flight recorder for AI agents.**  
Record every LLM call, every tool call, every error.
Replay the full run later — locally, no account.

[日本語](README.ja.md) · [15-second recorded offline demo](docs/demo/offline-replay.gif) · [Run it yourself](examples/reviewer_demo.py)

[![PyPI](https://img.shields.io/pypi/v/agentblackbox)](https://pypi.org/project/agentblackbox/)
![Python](https://img.shields.io/pypi/pyversions/agentblackbox)
[![CI](https://github.com/taku629/agentblackbox/actions/workflows/ci.yml/badge.svg)](https://github.com/taku629/agentblackbox/actions/workflows/ci.yml)
![License](https://img.shields.io/badge/license-MIT-blue)

---

## Why I built this

I built a handful of AI agents this year — small ones for side projects,
research, scheduling. They worked great in demos and quietly broke in
production. Every time something went wrong, my first question was the
same: *what did the agent actually do?* Stdout couldn't answer. The
hosted observability tools either wanted a credit card before I could
see anything, or they came bundled with a framework I wasn't already
using.

So I built the smallest possible thing that records every LLM call, every
tool call, and every error, and lets me replay the whole run later.
Local SQLite. Zero dependencies. One decorator.

That's AgentBlackBox.

---

## How it compares

| | AgentBlackBox | LangSmith | Langfuse | Phoenix (Arize) |
|---|---|---|---|---|
| Install in 5 seconds (`pip install`) | ✅ | ❌ (account first) | ⚠️ (Postgres needed) | ⚠️ (multiple deps) |
| Zero core dependencies | ✅ | ❌ | ❌ | ❌ |
| Local-first (no account, no cloud) | ✅ | ❌ | ⚠️ (self-host option) | ✅ |
| Replay-as-test (`MockBlackBox`) | ✅ | ❌ | ❌ | ❌ |
| Hosted Cloud option | 🔜 waitlist | ✅ | ✅ | ✅ |
| Built-in cost tracking (20+ models) | ✅ | ✅ | ✅ | ⚠️ |
| MIT license | ✅ | ❌ proprietary | ✅ | ✅ Elastic |

**TL;DR**: if you want a hosted dashboard with a polished UI and a credit
card form, use LangSmith or Langfuse — they're great. AgentBlackBox is
for the moment when you just want to know what your agent did *right
now*, on your laptop, before deciding whether to commit to a platform.

---

## Why local-first

Three reasons, in order of importance:

1. **Privacy by default.** Your prompts and tool results are usually the
   most sensitive thing in your app. Recording them to your own SQLite
   file means they never leave your machine unless you explicitly send
   them somewhere.
2. **No vendor lock-in.** The recording format is documented and exportable.
   You can move to LangSmith / Langfuse / your own warehouse anytime.
3. **It works offline.** Train rides, planes, customer SCIFs, air-gapped
   evals — observability shouldn't require an internet connection.

---

## Install

```bash
pip install agentblackbox                 # core only (zero dependencies)
pip install agentblackbox[dashboard]      # + web UI
```

Requires Python 3.10+.

**Release note:** PyPI's verified release is `0.2.0`; this repository's source is `0.2.2`. The quickstart below, `MockBlackBox`, and the share viewer APIs describe the source, not the older wheel. For package-specific commands and evidence, see [release parity and reviewer access](docs/REVIEWER_DEPLOYMENT.md).

---

## Quickstart (current checkout)

```python
from agentblackbox import BlackBox

# Drop-in decorator — existing code unchanged
@BlackBox.record(agent_name="researcher")
def run_agent(task: str):
    # your existing agent code here
    ...

run_agent("Summarize today's AI news")

# See what happened
sessions = BlackBox.list_sessions()
BlackBox.replay(sessions[0].session_id)
```

The decorator opens a local session. Use an SDK integration or explicit recording calls to capture individual LLM/tool events. See the [offline example](examples/reviewer_demo.py) for a runnable walkthrough.

## Cloud (Coming Soon)

A hosted version with team sharing, retention, alerting, and SSO is in
development. **It is not live yet.** The previously listed GitHub Pages landing page was unavailable during the portfolio review. Use the [recorded offline demo](docs/demo/offline-replay.gif) or [local quickstart](README.ja.md#手元でそのまま実行) instead.

Until then, you can already self-host the cloud-mode dashboard yourself
on any server you control:

## Self-hosted remote mode

You can mirror recordings to your own AgentBlackBox dashboard while still keeping the
local SQLite log:

```python
from agentblackbox import BlackBox
from agentblackbox.remote import RemoteStorage

remote_store = RemoteStorage(
    api_key="abx_...",
    endpoint="https://your-agentblackbox.example.com",
)

with BlackBox.session("researcher", storage=remote_store) as bb:
    bb.record_tool_call("search", {"q": "ai evals"}, {"hits": 12}, 83.4)
```

To run the dashboard with an API key for incoming event writes. The key does not protect dashboard reads; keep the dashboard on loopback or place it behind authenticated access before exposing it:

```bash
agentblackbox dashboard --cloud --host 127.0.0.1
```

---

## What gets recorded

| Event | Details |
|---|---|
| 🤖 **LLM call** | model, prompt, output, input/output tokens, cost, latency |
| 🔧 **Tool call** | name, arguments, return value, execution time |
| ❌ **Error** | type, message, full stack trace, timestamp |

All data is stored in a local SQLite file (`~/.agentblackbox/recordings.db`).  
The default local setup does not forward records. The optional remote storage mode forwards events to your configured server.

---

## Usage patterns

### Decorator
```python
@BlackBox.record(agent_name="coder")
def coding_agent(task):
    ...
```

### Context manager
```python
with BlackBox.session("planner") as bb:
    plan = agent.run(task)
    bb.record_tool_call("search", {"query": task}, result=plan)
```

### Manual recording
```python
with BlackBox.session("custom") as bb:
    bb.record_llm_call(
        model="gpt-4o",
        input_text="Summarize this",
        output_text="Here is a summary...",
        input_tokens=150,
        output_tokens=80,
        duration_ms=400.0,
    )
```

### OpenAI Agents SDK (auto-instrument)
```python
from agentblackbox.integrations import patch_openai_agents
patch_openai_agents()  # All agents recorded automatically
```

---

## Web Dashboard

```bash
agentblackbox dashboard --host 127.0.0.1
# → http://127.0.0.1:8765
```

- **Sessions** — all runs with status, cost, duration, auto-refreshes every 30s
- **Timeline** — step-by-step replay with expandable LLM inputs/outputs
- **Analytics** — daily cost trends, per-agent breakdown, model distribution

---

## CLI

```bash
agentblackbox sessions                    # list all sessions
agentblackbox replay <session_id>         # console replay
agentblackbox export <session_id>         # JSON export
agentblackbox share <session_id>          # share-link URL (no server)
agentblackbox dashboard --host 127.0.0.1 --port 8765  # local web UI
```

### Share links — without a server

`agentblackbox share <session_id>` gzips the full session and base64-encodes
it into the URL fragment. There is no upload step and no account — the
recording lives in the URL itself. It is encoded, not encrypted: anyone who later obtains the link can read its contents. Only share synthetic or explicitly reviewed data.

```bash
$ agentblackbox share 7f1c…  
https://agentblackbox.dev/view#z=H4sIAAAA…
```

An available viewer renders the timeline of LLM calls, tool calls, and errors. The default hosted viewer could not be verified in the portfolio review; use the local CLI replay or the offline recording when evaluating the project. Override the host with `--base-url` or
`AGENTBLACKBOX_SHARE_BASE_URL` if you self-host the viewer (the entire
viewer is a single static HTML file in `site/view.html`).

Very large sessions are auto-truncated to keep the URL under ~24KB; the
viewer shows a banner when this happens.

---

## Cost tracking

Supports 20+ models with automatic cost calculation:

| Provider | Models |
|---|---|
| OpenAI | gpt-4o, gpt-4o-mini, gpt-4-turbo, gpt-3.5-turbo, o1, o1-mini, o3-mini |
| Anthropic | claude-opus-4-7, claude-sonnet-4-6, claude-haiku-4-5, claude-3-5-sonnet, claude-3-opus, claude-3-haiku |

Unknown model names fall back to family-prefix pricing
(e.g. `claude-sonnet-*` → Sonnet rates) so new releases work without a code change.

---

## Roadmap

The library is intentionally small, but a few things are explicitly on
the table. Open an issue if any of these block you and I'll prioritize.

**v0.3 — privacy & safety**
- Redaction hooks: pluggable filter for sensitive substrings (API keys,
  PII, customer data) before recordings are written to disk.
- Configurable retention for the local SQLite store (e.g. "keep 30 days").
- Optional encryption-at-rest for the recordings DB.

**v0.4 — interoperability**
- OpenTelemetry OTLP exporter as an *optional* extra
  (`pip install agentblackbox[otel]`). Core stays zero-dep.
  Lets you start local and ship recordings to Honeycomb, Datadog,
  Grafana, or your own OTel stack without rewriting code.
- LlamaIndex auto-instrument
- CrewAI auto-instrument

**v0.5 — wider stack**
- AutoGen auto-instrument
- Node/TypeScript SDK (separate package, same wire format)
- Recording format spec — versioned, JSON-schema-validated.

**Cloud (separate product)**
- See [Cloud](#cloud-coming-soon) above. Beta is free; pricing TBD.

---

## License

MIT © 2026 Takumu Hata
