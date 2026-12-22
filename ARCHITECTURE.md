# Forecast bot architecture

This guide follows a question from selection to scoring. The main example uses the defaults in the [external cron workflow](.github/workflows/external-cron-forecast.yaml) at commit `485c748` (21 December 2026). A local CLI invocation has different defaults. For commands and credentials, see the [README](README.md#setup).

- [Entry points and queue](#entry-points-and-queue)
- [Research and evidence](#research-and-evidence)
- [Page and API access](#page-and-api-access)
- [What each forecaster sees](#what-each-forecaster-sees)
- [Ensemble and aggregation](#ensemble-and-aggregation)
- [Model routing and budgets](#model-routing-and-budgets)
- [Submission and persistence](#submission-and-persistence)
- [Tracing a decision](#tracing-a-decision)
- [Evaluation and diagnostics](#evaluation-and-diagnostics)

## Entry points and queue

```mermaid
flowchart LR
    CLI["python -m bot"] --> Main["CLI and preflight"]
    Cron["External cron dispatch"] --> Main
    Main --> Queue["Question queue"]
    Cup["Cup workflow"] --> Queue
    Queue --> Research["Research"]
    Research --> Ensemble["Forecast ensemble"]
    Ensemble --> Files["Local artifacts"]
    Files -->|Submission enabled and forecast available| Post["Metaculus forecast and private comment"]
    Files -->|Separate publisher| Library["Supabase library"]
    Library --> Scores["Outcome scoring"]
    Library --> Audit["Diagnostics and fact audits"]
```

[bot/__main__.py](bot/__main__.py) launches [forecasting_bot.py](bot/run/forecasting_bot.py). The CLI validates credentials and routing, resolves tournament aliases, deduplicates question IDs and sets the run context. The [Cup workflow](.github/workflows/test-one-metaculus-cup-question.yaml) selects questions in inline Python and calls the same orchestrator directly.

| Setting | Local CLI defaults | External cron workflow defaults |
| --- | --- | --- |
| Invocation | `python -m bot` | `workflow_dispatch`, with scheduling outside this repository |
| Tournament | `fall-2026-ai` | Same. MiniBench requires `include_minibench` |
| Submission | Enabled unless `--no-submit` | Enabled unless `no_submit` is true |
| Forecast count | `--num-runs` defaults to 3 | Checked brief models plus one if a raw model is selected. The legacy `num_runs` input is ignored |
| Questions in flight | `QUESTION_CONCURRENCY=0` allows all | 2, configurable via repository variable |
| Per-question timeout | 1,200 seconds | 10,800 seconds with SoCLaaS research, 1,200 with `original` |
| Research configuration | Process environment and root `.env` | `research_models=soclaas`, independent forecaster selection |

[orchestrator.py](bot/run/orchestrator.py) owns the queue and the lifetime of a question.

1. **Discover.** In tournament mode, list open questions at startup and refresh as workers finish, at most once per 60 seconds by default. The queue sorts by tournament order, then closing time, then arrival. Explicit questions retain their order after listed questions.
2. **Claim.** Start the timeout when a worker takes a question. Fetch the post again and skip closed or previously forecasted questions. Each task has its own trace, source ledger scope, scrape deduplication scope and outage tracking.
3. **Run.** Research, forecast, write artifacts and optionally post. An exception normally earns one more attempt if the question is still open. A propagated `HardLimitExceededError` bypasses that retry. An abstention is a completed result.
4. **Finish.** Stop starting questions at `RUN_TIME_LIMIT_SECONDS - QUESTION_TIMEOUT_SECONDS` after queue startup. With the six-hour run budget and three-hour timeout, new starts stop around hour three. Remaining questions wait for a later invocation. Unrecovered question errors cause the run to fail after summaries are logged.

## Research and evidence

[run_research](bot/research/pipeline.py) coordinates the providers. The arrows below show dependencies. Tasks on separate branches can overlap, and optional branches depend on configuration and available sources.

```mermaid
flowchart TD
    Q["Question and resolution criteria"] --> News["AskNews and relevance filter"]
    Q --> Sources["Resolution pages, history and embedded data"]
    News --> Plan["Evidence plan"]
    Plan --> Markets["Kalshi, Manifold, Polymarket"]
    Plan --> Hits["Web search results"]
    Hits --> Pages["Rank, scrape and extract"]
    Hits -.-> History["History Builder"]
    Hits -.-> Explorer["Source Explorer"]
    Sources --> Explorer
    Sources --> Pool["Included provider sections"]
    Explorer --> Pool
    History --> Pool
    Markets --> Pool
    Pages --> Pool
    News --> Pool
    Plan --> Pool
    Pool --> Check["Check evidence and plan retries"]
    Check -->|Queries or tasks| Extra["Focused search and specialist agents"]
    Extra -->|New sections| Recheck["Reconcile the evidence check"]
    Recheck --> Views["Build brief and raw view"]
    Check -->|No new sections| Views
```

**Initial research.** The [resolution scraper](bot/research/resolution/resolution_criteria_scraper.py) starts alongside [AskNews](bot/research/news/asknews_research.py). The [news filter](bot/research/news/asknews_filter.py) selects material for the [evidence plan](bot/research/evidence_plan.py). The plan identifies the evidence needed to answer this specific question.

**Search and markets.** The three [market providers](bot/research/markets/) run concurrently. [Web search](bot/research/search/web_search.py) plans queries once, tries enabled engines in order (SerpAPI, Tavily, Firecrawl) and stops at the first nonempty result set. Ranking, [scrape cycles](bot/research/search/scrape_cycles.py) and extraction then run on that set. An extraction failure does not restart the search on a different engine. The process remembers engines with exhausted credits or authentication failures.

**Additional research.** The [Source Explorer](bot/research/resolution/source_explorer.py) can follow a named resolution site even when its summary already reports a value. The [History Builder](bot/research/history/history_builder.py) assembles checked historical tables. Both can wait briefly for web results and proceed if that wait expires. The workflow sets `HISTORY_BUILDER=auto`. Locally it defaults to off. [Specialists](bot/research/specialist.py) follow the History Builder setting unless overridden.

**Evidence check.** The checker separates an already published resolution value from three forecasting inputs — current state, rate or base rate, and the main signal's track record. A future event can have strong evidence and still be marked `partial`. Additional planners can contribute search queries in parallel. The main check supplies any specialist tasks.

**Targeted follow-up.** Pooled queries can trigger another search regardless of the status label. If the check fails, the plan can supply queries. The retry prefers the successful engine and respects the remaining input reserve. Specialists run alongside it. New included sections trigger a second check. If that fails, the earlier verdict survives. The trace also records excluded providers. If no sections survive, the pipeline returns a warning and skips compilation.

## Page and API access

Different callers share retrieval code. This distinction matters when deciding where to add a data source.

| Need | Implementation |
| --- | --- |
| Read a URL from search or the question | [fetch.py](bot/scrapers/fetch.py) applies a search or resolution policy and tracks adequacy, deduplication and credits. |
| Find a value through a documented API | [api_agent.py](bot/research/agents/api_agent.py) interprets an `ApiAsk`, explores the documentation and selects records. |
| Handle HTTP requests, keys, specifications and pagination | [api_caller.py](bot/research/agents/api_caller.py) owns `KNOWN_APIS` and the shared GET implementation. |
| Retrieve an exact historical series | [known_series.py](bot/research/resolution/known_series.py) uses the request layer directly for recognized Treasury and FRED URLs. |
| List tournament posts or submit a forecast | [metaculus_client.py](bot/run/metaculus_client.py) owns Metaculus account operations. Market research also retains its own clients. |

**Page retrieval order.** The fetcher tries an applicable [file reader](bot/scrapers/adapters/) for PDFs, Google Sheets or SEC filings, checks for PDFs served at other URLs, and considers direct API URLs or a site's API. Generic retrieval proceeds through Firecrawl, Crawl4AI, a Firecrawl render wait and an eligible Wayback snapshot. A successful read ends the search. Policy, remaining credits and page type can skip steps. If all usable attempts are thin, the fetcher returns the longest with a warning. Resolution pages get first claim on the shared Firecrawl budget.

**API Caller.** Research agents and the fetcher can ask for information by API name or documentation URL. Code loads the specification or documentation. A SoCLaaS model uses a [bounded action loop](bot/research/agents/loop.py) to request and inspect replies. The default limits are 10 turns and 900 seconds for that loop. The model selects reply IDs and items. Code copies the items from stored responses, checks numbers in the model's note against retained evidence and returns the original replies for further inspection. This path is Python-only.

**Resolution data.** For numeric and discrete questions, the scraper tries recognized series sources before [discovering series](bot/research/resolution/series_discovery.py) on the primary page. The [series gate](bot/research/resolution/series_gate.py) identifies valid data and the [reducer](bot/research/resolution/series_reduce.py) computes forecast-ready summaries. [Embedded tables](bot/research/resolution/embedded_tables.py) can contribute to every question type, even when a series was found. Archived page history and update timestamps provide additional context when available.

## What each forecaster sees

The pipeline returns a `ResearchBundle` containing the evidence plan, included provider results, artifact check, degraded search providers, compiled report and raw view.

```mermaid
flowchart LR
    Sections["Included sections"] --> Clean["Clean and deduplicate"]
    Clean --> Draft["Compile draft"]
    Draft -->|SoCLaaS| Review["Audit draft"]
    Review --> Quotes["Check evidence quotes"]
    Draft -->|Other routes| Quotes
    Clean -->|Compiler unavailable| Fallback["Heuristic report"]
    Quotes --> Brief["Brief with status and search warnings"]
    Fallback --> Brief
    Sections --> Raw["Joined sections with artifact status"]
    Brief --> Models["Brief forecasters"]
    Raw --> Last["Optional raw forecaster"]
```

- **Brief.** The [compiler](bot/brief/compiler.py) sends whole cleaned sections to the writer. The 400,000-character fitting helper remains available to evaluation tools. The live path bypasses it. The SoCLaaS path can audit the draft before [quote enforcement](bot/brief/quotes.py). The check matches Key Evidence quotations against the question, formatted artifact check and cleaned sections collectively. It cannot establish that the attributed URL is the original source of a quotation.
- **Fallback.** If compilation fails, returns no usable report or is refused by the budget, a deterministic report built from the cleaned research can keep forecasting moving.
- **Raw view.** The last member can read the included provider sections before compiler cleaning and selection. These sections have already passed provider filtering and extraction. For original page content, inspect the trace. The raw view receives the artifact status banner. The brief also receives any search degradation warning.

## Ensemble and aggregation

[base.py](bot/forecasters/base.py) cycles through the configured pool, substitutes the last run with the raw prompt when enabled and available, then calls the models concurrently. A single run always gets the brief. The workflow adds a slot for raw research when computing the CLI count, so the default two checked models still receive the brief.

The default workflow assigns these weights when all three runs survive and the weighted average applies.

| Question type | First brief run | Second brief run | Raw run |
| --- | --- | --- | --- |
| Binary and multiple choice | Claude Opus 5.6 (50%) | GPT-6.1 Sol (25%) | SoCLaaS (25%) |
| Numeric and discrete | Claude Fable 5.2 (50%) | Claude Opus 5.6 (25%) | SoCLaaS (25%) |

The `numeric_fable_lineup` switch sets a separate numeric pool and weights. The number of slots still comes from the general forecaster checkboxes. Locally, [config.py](bot/config.py) defaults to the routing profile's pool with equal weights. The default OpenRouter profile uses Opus and Sol on the brief and Sonnet 5.6 on raw research.

A failed validator gets one repair attempt. Truncation or a provider error counts as a failed call. A failed brief run can be replaced once by `FORECASTER_BACKUP_MODEL` (GPT-6 Astra in the workflow). Raw runs have no such replacement. The aggregator computes weights over surviving runs, splitting a named model's share across repeated runs and dividing the remainder among unnamed runs.

| Forecaster | How it combines usable results | If no run survives |
| --- | --- | --- |
| [Binary](bot/forecasters/binary.py) | Weighted mean below 30 percentage points of spread. At or above 30 points, a tiebreaker reads the rationales and supplies one estimate. A truncated tiebreaker falls back to the mean. | Returns 50% |
| [Multiple choice](bot/forecasters/multiple_choice.py) | Normalize each run's probabilities, then take the weighted mean per option. | Returns a uniform distribution |
| [Numeric and discrete](bot/forecasters/numeric.py) | Render distributions on the question grid, check units, support, off-grid mass and consistency. Repair coarse support where applicable. Average probability masses for PMF questions and quantiles otherwise, then standardize the cumulative distribution for submission. | Returns `None` and abstains |

The workflow explicitly assigns Claude Fable 5.2 to the binary tiebreaker. Binary calibration then multiplies log-odds by `BINARY_CALIBRATION_STRETCH` (default 1.5). The adjustment stops at 10% or 90% and leaves probabilities already outside those bounds unchanged. `extra.raw_probability` records the value before calibration when a run survived.

**Parsing limits.** The binary parser takes the last percentage in the response. Multiple choice takes the last number on each number-bearing line and maps the final N values to options by position. Check the transcript if a result looks reversed or contradicts the rationale. These validators can accept malformed answers. Both fallback distributions above remain eligible for submission.

## Model routing and budgets

- [provider.py](bot/llm/provider.py) selects the `LLM_ROUTING` profile (`openrouter` or `openai`), resolves roles and task labels, shapes requests and gates endpoint traffic. The CLI runs preflight before selecting questions. This checks configuration and keys without probing availability.
- Locally, `TIER1_MODEL` and `TIER2_MODEL` can change roles. Explicit ensemble settings in [config.py](bot/config.py) override profile defaults. The external cron workflow deliberately omits both tier variables. It configures the research labels and forecasters separately.
- `research_models=soclaas` sets `QWEN_RESEARCH_LABELS=recommended`. This routes selected tasks including brief writing to SoCLaaS while leaving the evidence plan on its regular route. `qwen` is a legacy alias for this mode. `soclaas-qwen-only` narrows the chain to Qwen. `original` disables those label overrides.
- With `QWEN_LADDER=1`, [clients.py](bot/llm/clients.py) uses the [SoCLaaS retry logic](bot/llm/qwen_ladder.py). The default [model chain](bot/llm/soclaas_models.py) is `deepseek-v4.1-flash` → `x-test-4` → `glm-5.3-flash` → `qwen3.8:27b`. Eligible failures can move to later models. Image-reading labels have their own selection. A gateway outage can short-circuit later calls for that question. The chain stays on SoCLaaS. The ensemble's brief backup is a separate decision.
- [cost_manager.py](bot/llm/cost_manager.py) maintains run and question ledgers. Estimated paid input and output have separate question limits of 375,000 and 62,500 tokens. A reserve protects compilation and forecasting from optional research. The combined `--token-limit` (alias `--cost-limit`, environment `OPENROUTER_COST_HARD_LIMIT_USD`) also measures estimated tokens. Zero disables only the combined limit. Quota traffic appears in usage totals but is excluded from paid token totals. Firecrawl credits have a [separate budget](bot/scrapers/firecrawl_scrape.py).

## Submission and persistence

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant F as Question files
    participant M as Metaculus
    participant P as Publisher
    participant S as Supabase
    O->>F: Write research.md after research
    O->>O: Aggregate and prepare optional short comment
    O->>F: Write runs.md, audit.md and finish trace
    O->>F: Atomically replace forecast.json
    par If submitting a usable forecast
        O->>M: Post prediction
        opt Comment prepared and prediction accepted
            O->>M: Post private comment
        end
    and If publishing is configured
        P->>F: Read completed forecast files
        P->>S: Upsert records and upload artifacts
    end
```

[QuestionArtifacts](bot/run/artifacts.py) writes under `docs/runs/<timestamp>/<question_id>_<slug>/`. The shared `run.log` sits one level above. [Provenance](bot/run/provenance.py) supplies the schema version, run ID, commit, workflow, profile and CLI context. In Actions the run ID includes the workflow attempt.

**Submission caveat.** The orchestrator sets `submitted` from the submit flag and abstention state before the prediction request. `posted_comment` contains the prepared [short summary](bot/run/forecast_comment.py) or fallback. Either request can still fail. Check the POST result in the run log or Metaculus when confirmation matters. A retry can skip a question if the prediction succeeded but the comment failed.

[publish_runs.py](eval_tools/publish_runs.py) runs separately. The external workflow can watch for files every 60 seconds and performs a final best-effort pass even on failure. Without Supabase credentials it skips publishing. A local CLI run writes local files only. `--no-submit` suppresses Metaculus writes but still allows research calls, artifact creation and a separately configured publisher.

## Tracing a decision

| Question | Where to look |
| --- | --- |
| What was forecast? | `forecast.json` contains the question snapshot, `run_values`, `extra.ensemble`, final forecast, payload, timings and usage. Check for dropped or replacement runs before aligning values with models. |
| Which model served a request? | Compare `llm_calls[].model_used`, endpoint and task with the ensemble and `trace/qwen_attempts.jsonl` when available. `provenance.routing` describes the base profile and can differ from workflow overrides. An ensemble entry may say only `soclaas`. |
| What did each model read? | `research.md` includes provider sections and the brief. `runs.md` records the shared brief prompt and individual transcripts. For the raw member inspect the `raw_view` trace event, even when the prompt heading says it was identical. |
| Where did a fact disappear? | Follow the source through `evolution.md`, `trace/trace.jsonl` and its referenced files. Compare extraction, provider section, `compiler_input`, draft, quote check and final brief. |
| What did it cost? | `audit.md` combines the usage ledger, [URL events](bot/trace/source_ledger.py) and fetch budget. The [call logger](bot/trace/call_log.py) writes external call details to `trace/calls.jsonl`. The question ledger and timings close before the optional comment summary and POST requests. |

[research_trace.py](bot/trace/research_trace.py) records `reads` for material used to produce an output, `shown` for context or instructions, and `writes` for the result. That distinction lets the audit follow a passage without treating every instruction as a source. Older runs may need [legacy translation](diagnostics/lineage_legacy.py).

## Evaluation and diagnostics

The [database migrations](db/migrations/) define the library, storage access, diagnostic results and lineage. The key for one forecast is `(run_id, question_id)`. The publisher stores the original record in `forecasts.raw`, call rows in `llm_calls` and files in the private `forecast-runs` bucket.

| Workflow | What it does |
| --- | --- |
| [Score outcomes](.github/workflows/score-outcomes.yaml) | Daily at 03:17 UTC or on dispatch, [refresh resolutions](eval_tools/score_outcomes.py) and [score forecasts](eval_tools/score_forecasts.py) using binary Brier, mean per-option squared error or range-normalized CRPS. |
| [Model scores](.github/workflows/model-scores.yaml) | [Compare models](eval_tools/model_scores.py) on resolved questions. Selection prefers the latest record flagged submitted, falling back to the latest run. Model labels come from ensemble records. The SQL `accuracy_by_model` view groups by configured tiers. |
| [Diagnose forecast](.github/workflows/diagnose-forecast.yaml) | [Load a stored run](eval_tools/diagnose_run.py), run checks and build the evidence graph. See the [lineage format](diagnostics/LINEAGE.md) for database fields, step files and schema. |
| [Fact audit](.github/workflows/fact-audit.yaml) | [Version 1](fact_audit/v1.py) attributes brief items and costs to modules. [Version 2](fact_audit/pilot.py) compares passages selected by auditors and [follows them](fact_audit/follow.py) through the graph. A missed text match can also mean paraphrasing or an incomplete trace. |
| [Brief loss study](.github/workflows/brief-loss-study.yaml) | [Measure retention](eval_tools/brief_loss_study.py) across forecasts and classify a sample for relevance. |
| [Backfill](.github/workflows/backfill-library.yaml) and [storage check](.github/workflows/storage-check.yaml) | Republish retained workflow artifacts or inspect storage usage. The storage check also runs weekly. |

When the forecast record changes incompatibly, update the schema version, publisher and dependent readers together. When a research step changes, keep its trace references aligned with the inputs it actually uses. Recheck the workflow defaults above whenever the ensemble or research routing changes.
