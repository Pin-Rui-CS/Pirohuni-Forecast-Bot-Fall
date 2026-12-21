# Pirohuni Forecast Bot Fall

The bot researches open Metaculus questions, combines forecasts from several
models and saves the evidence and predictions for later analysis. By default,
it submits predictions and private comments. Use `--no-submit` for a dry run.

## Architecture

**[Read the architecture guide](ARCHITECTURE.md)** for diagrams, workflow
defaults, failure handling and instructions for tracing a forecast.

| Stage | Start here | What it does |
| --- | --- | --- |
| Select questions | [CLI](bot/run/forecasting_bot.py) and [orchestrator](bot/run/orchestrator.py) | Validate settings, prioritize tournaments and deadlines, skip prior forecasts and retry eligible failures. |
| Gather evidence | [Research pipeline](bot/research/pipeline.py) | Coordinate news, resolution sources, web search, markets, historical tables and targeted follow-up. |
| Read sources | [Fetcher](bot/scrapers/fetch.py) and [API Caller](bot/research/agents/api_agent.py) | Retrieve pages, files and selected records from API replies. |
| Prepare inputs | [Compiler](bot/brief/compiler.py) | Create a brief with checked quotes. An optional ensemble member gets the uncompiled provider sections. |
| Forecast | [Ensemble runner](bot/forecasters/base.py) | Validate responses, repair or replace failed runs and apply [type-specific aggregation](ARCHITECTURE.md#ensemble-and-aggregation). |
| Record and submit | [Artifacts](bot/run/artifacts.py) and [Metaculus client](bot/run/metaculus_client.py) | Save the question record before posting the forecast and optional private comment. |
| Evaluate | [Scoring](eval_tools/score_outcomes.py), [diagnostics](diagnostics/) and [fact audits](fact_audit/) | Score resolved forecasts and trace evidence through stored runs. |

## Choosing models

The CLI supports role overrides through `TIER1_MODEL` and `TIER2_MODEL`.
The [external cron workflow](.github/workflows/external-cron-forecast.yaml)
chooses research and forecast models separately. See the
[workflow lineup](ARCHITECTURE.md#ensemble-and-aggregation) for its defaults.

For example, these local settings select Astra and Qwen.

```bash
TIER1_MODEL=openai/gpt-6-astra
TIER2_MODEL=qwen3.8:27b
```

With three runs, the default raw view enabled and no explicit pool overrides,
the CLI assigns the following inputs.

| Run | Model | Endpoint | Reads |
|---|---|---|---|
| 1 | `openai/gpt-6-astra` | OpenRouter | compiled brief |
| 2 | `qwen3.8:27b` | SoCLaaS | compiled brief |
| 3 | `qwen3.8:27b` | SoCLaaS | raw research |

With one run, only the first brief model forecasts. Leaving both tiers unset
uses the `LLM_ROUTING` profile. The choices are `openrouter` (default) and
`openai` (direct OpenAI API). `LLM_PROVIDER` is the legacy setting.
`FORECASTER_MODELS`, `NUMERIC_FORECASTER_MODELS` and `HETEROGENEOUS_RUN_MODEL`
can override the lineup. [provider.py](bot/llm/provider.py) handles request
format, token allowances, pricing and endpoint selection.

### SoCLaaS

The NUS SoC gateway uses a separate quota. The bot spaces requests at 24 per
minute. The `soclaas` role resolves to the first model in `SOCLAAS_MODEL_CHAIN`.
With `QWEN_LADDER=1`, eligible failures can move to later gateway models.
See [model routing and budgets](ARCHITECTURE.md#model-routing-and-budgets)
for task overrides, fallback behavior and accounting.

## Artifacts

Each question writes `docs/runs/<timestamp>/<question_id>_<slug>/`:

| File | Contents |
|---|---|
| `research.md` | evidence plan, included provider sections and compiled brief |
| `runs.md` | brief prompt, run transcripts, aggregate rationale and any prepared comment |
| `audit.md` | per-call token / cost / quota table plus a URL ledger with per-tool rollups |
| `forecast.json` | machine-readable record for scoring and replay |
| `evolution.md` + `trace/` | research steps, raw forecaster input and call logs when tracing is enabled |

The shared `docs/runs/<timestamp>/run.log` holds the whole run. `docs/` is
gitignored; the GitHub Actions workflows upload it as a build artifact instead.

## Cost and usage tracking

The [cost manager](bot/llm/cost_manager.py) estimates input tokens from the
serialized request at 3.2 characters per token. It checks paid requests
against the question budget and records the usage reported by the endpoint.
The question ledger closes before the optional comment summary.

How cost is worked out depends on the route that served the call:

| `cost_source` | Used by | Cost figure |
|---|---|---|
| `native` | OpenRouter | the cost the response reports |
| `price_table` | OpenAI direct | computed from `llm_provider.PRICES` (keep it in sync with OpenAI's pricing) |
| `quota` | SoCLaaS | `$0`, with usage recorded separately as quota microdollars |

`audit.md`'s table carries `endpoint`, `cost usd` and `quota ud` columns for
every call, so a `$0.000000` row can be told apart as a free route, a model
missing from the price table, or a call that never billed. The summary also
reports `total_paid_input_tokens` (excluding free routes),
`total_quota_microdollars` and `endpoints_used`.

On OpenRouter the bot also logs the key's remaining credit before and after each
run via `GET https://openrouter.ai/api/v1/key`, as a billing-side comparison.

Set an optional combined limit with `OPENROUTER_COST_HARD_LIMIT_USD` or
`--token-limit` / `--cost-limit`. The unit is **estimated paid tokens**.
Zero disables the combined limit. Separate per-question input and output
limits still apply. Forecast runs and the binary tiebreaker also use
`FORECAST_MAX_OUTPUT_TOKENS` (default 20,000).

## Research

The [research diagram](ARCHITECTURE.md#research-and-evidence) shows how the
evidence plan, web results, history tables, source exploration and specialists
feed the evidence check. The [two research views](ARCHITECTURE.md#what-each-forecaster-sees)
explain what reaches the models.

## API Caller

The [API Caller](ARCHITECTURE.md#page-and-api-access) uses Python to discover
documentation and make GET requests. The model selects items and code copies
them from the replies. See [KNOWN_APIS](bot/research/agents/api_caller.py)
for the registry and shared request implementation.

## Forecast library

The forecast workflows can publish runs to a private Supabase project for
long-term storage and analysis. A local CLI run only writes files unless
you invoke the publisher separately.

- **What is stored.** One row per question per run, one row per LLM call, and
  later an outcome and a score. The question's files (`forecast.json`, the
  markdown files gzipped, `trace/` as a tarball) go to a private storage bucket
  under `runs/<run_id>/<question_id>/`. The publisher also accepts dry runs.
  The `submitted` flag records intent before the POST. Check the run log for
  confirmation.
- **Provenance.** Each `forecast.json` includes a run ID, commit, workflow,
  routing profile and schema version. Compare the profile with the ensemble
  and call ledger to [identify the models used](ARCHITECTURE.md#tracing-a-decision).
- **Changing `forecast.json`.** The database stores each file verbatim in a
  `raw` JSON column and promotes only stable fields to columns. Adding a field
  needs nothing. Renaming or restructuring one means bumping `SCHEMA_VERSION` in
  `bot/run/provenance.py` and teaching `eval_tools/publish_runs.py` and the views in
  `db/migrations/` to read both shapes; stored rows are never rewritten. Records
  from before provenance existed are published as `schema_version` 1, with
  per-call costs recovered from the rendered usage table.
- **Publishing.** Forecast workflows run `eval_tools/publish_runs.py` as a
  best-effort step. It skips publishing when credentials are absent.
- **Scoring.** `score-outcomes.yaml` runs daily, checks unresolved questions
  against Metaculus, and scores forecasts once they resolve (Brier for binary
  and multiple choice, CRPS for numeric) using the same code as
  `eval_tools/score_forecasts.py`.
- **Access.** Row-level security lets only a signed-in user read anything; the
  anon key alone reads nothing. `SUPABASE_SERVICE_KEY` has full write access and
  belongs only in GitHub secrets and your local `.env`.

Views ready for analysis: `forecast_library` (forecasts with outcomes and
scores), `accuracy_by_model`, `cost_by_week`.

### Setting it up

1. Create a Supabase project and note its URL and service-role (secret) key.
2. Apply the SQL files in [db/migrations](db/migrations/) in numerical order.
   The first two create the library and private `forecast-runs` bucket.
   The next two add diagnostics and lineage.
3. Under Authentication, create your own user, then turn off new sign-ups so
   that user is the only one who can read the library.
4. Add `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` as GitHub repository secrets
   (and to `.env` to publish local runs).
5. Dispatch **Backfill the forecast library from saved artifacts** once, to
   publish the result artifacts GitHub still holds before they expire.

To check a runs folder without writing anything:

```bash
poetry run python eval_tools/publish_runs.py docs/runs --dry-run
```

## Setup

```bash
poetry install
cp .env.example .env
```

Use a single `.env` at the repository root. See [.env.example](.env.example)
for configuration examples.

| Variable | When needed | Purpose |
|---|---|---|
| `METACULUS_TOKEN` | always | Fetch question details and submit forecasts |
| `ASKNEWS_CLIENT_ID` + `ASKNEWS_SECRET` | always | AskNews OAuth credentials (or `ASKNEWS_API_KEY` instead, never both) |
| `OPENROUTER_API_KEY` | any model on OpenRouter (the default) | LLM calls |
| `OPENAI_API_KEY` | `LLM_ROUTING=openai` | LLM calls on the direct OpenAI API |
| `SOCLAAS_API_KEY` | when using the SoC gateway | Research tasks, agents and SoCLaaS forecasts |
| `SERPAPI_API_KEY` / `TAVILY_API_KEY` / `FIRECRAWL_API_KEY` | recommended | Web search and scraping |
| `FRED_API_KEY` | optional | FRED through the API Caller |
| `GITHUB_TOKEN` | optional | GitHub's API through the API Caller (1,000 requests an hour instead of 60) |
| `TIER1_MODEL` / `TIER2_MODEL` | optional | Which models fill each role (see Choosing models) |
| `LLM_ROUTING` | optional | Preset when the tier models are unset: `openrouter` (default) or `openai` |
| `OPENROUTER_COST_HARD_LIMIT_USD` | optional | Combined paid token limit per question, disabled at `0` |
| `QUESTION_CONCURRENCY` | optional | Questions forecast in parallel; `0` (default) runs all at once |
| `ENABLE_*_RESEARCH` | optional | Per-provider toggles, all `true` by default |
| `SUPABASE_URL` / `SUPABASE_SERVICE_KEY` | optional | Publish runs to the forecast library |

The CLI checks profile credentials at startup. Check the keys for any
additional models selected through workflow or environment overrides.

Never commit `.env`.

### GitHub Actions

Workflows read credentials from **repository secrets** and settings from
**repository variables** (Settings → Secrets and variables → Actions). Each
workflow lists the names it passes through, so a secret or variable that no
workflow references never reaches the bot.

The [external cron workflow](.github/workflows/external-cron-forecast.yaml)
runs on `workflow_dispatch`. It accepts research and forecaster selections
as inputs and computes the run count from those choices. It does not pass
`TIER1_MODEL` or `TIER2_MODEL`. Its default concurrency is two questions.
See [entry points and queue](ARCHITECTURE.md#entry-points-and-queue) for a
comparison with local defaults and [evaluation workflows](ARCHITECTURE.md#evaluation-and-diagnostics)
for scoring, diagnostics and audits.

## Usage

Dry run with examples:

```bash
poetry run python -m bot --mode examples --no-submit
```

Dry run on the default tournament:

```bash
poetry run python -m bot --mode tournament --no-submit
```

Dry run on specific tournaments:

```bash
poetry run python -m bot --mode tournament --tournament fall-2026-ai minibench --no-submit
```

Dry run with Astra and Qwen:

```bash
TIER1_MODEL=openai/gpt-6-astra TIER2_MODEL=qwen3.8:27b \
  poetry run python -m bot --mode tournament --no-submit
```

Submit forecasts:

```bash
poetry run python -m bot --mode tournament --tournament fall-2026-ai
```

Use fewer runs while debugging:

```bash
poetry run python -m bot --mode tournament --tournament fall-2026-ai --num-runs 1 --no-submit
```

## CLI reference

| Flag | Default | Description |
|---|---|---|
| `--mode` | `tournament` | `tournament` or `examples` |
| `--tournament` | `fall-2026-ai` (Fall FutureEval 2026) | One or more tournament aliases or raw integer IDs |
| `--no-submit` | off | Dry run; no forecasts or comments are posted |
| `--num-runs` | `3` | Number of forecast runs per question; must be at least 1 |
| `--token-limit`, `--cost-limit` | `OPENROUTER_COST_HARD_LIMIT_USD` | Optional estimated-token hard limit per question; `0` tracks only |

## Tournament aliases

| Alias | Tournament |
|---|---|
| `fall-2026-ai` | **Fall FutureEval 2026 — current default** (project 33121) |
| `metaculus-cup` | Metaculus Cup Fall 2026 |
| `minibench` | MiniBench |
| `spring-2026-ai` | Spring 2026 AI Benchmarking |
| `summer-2026-ai` | Summer FutureEval 2026 |
| `summer-2026-cup` | Metaculus Cup Summer 2026 |
| `fall-2025-ai` | Fall 2025 AI Benchmarking |
| `q1-2025-ai` | Q1 2025 AI Benchmarking |
| `q4-2024-ai` | Q4 2024 AI Benchmarking |
| `q1-2025-cup` | Q1 2025 Quarterly Cup |
| `q4-2024-cup` | Q4 2024 Quarterly Cup |
| `axc-2025` | AXC 2025 |
| `ai-2027` | AI 2027 |

## Testing

The local `tests/` directory is gitignored. The following examples require
a checkout that already has those files.

```bash
python tests/test_route_equivalence.py
python tests/test_publish_runs.py
python tests/test_score_outcomes.py
```

`test_route_equivalence.py` checks that request shaping for the `openrouter`
and `openai` presets still matches 550 saved request snapshots. Run it after any
change to `bot/llm/provider.py`; regenerate the snapshots (`--regenerate`) only when
a change to the requests is intended.

The other two exercise the forecast library offline, with no network or
database: what the publisher sends for current and legacy records, and that
daily scoring neither skips nor repeats forecasts.

## Before submitting for real

1. Run with `--no-submit`.
2. Inspect the generated run folder under `docs/runs/`, including `audit.md` for cost.
3. Confirm the startup check passes: `METACULUS_TOKEN`, AskNews credentials, and a key for every endpoint your chosen models use.
4. Use `--num-runs 1` while debugging to reduce cost (keeping in mind a single run skips the ensemble).
