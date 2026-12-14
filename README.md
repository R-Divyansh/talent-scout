# Talent Market Scout Agent

A human-in-the-loop AI agent that transforms a hiring request
(e.g., "Data Analyst, Bangalore") into an evidence-backed talent
market brief covering relevant job postings, advertised salaries,
in-demand skills, hiring activity, and potential recruitment difficulty.

Built using LangGraph, LangChain, Google Gemini, the Adzuna Jobs API,
Pydantic, and Streamlit.

**Live Demo:** [Talent Market Scout](https://talent-market-scout-d.streamlit.app/)

**Demo Video:** Coming soon

**GitHub Repository:** [R-Divyansh/talent-scout](https://github.com/R-Divyansh/talent-scout)

---

## What it does

1. Reads a hiring request and determines whether it is sufficiently
   clear. If not, it **pauses** and asks 1–3 clarification questions.
2. Drafts a search plan containing the country, location, title
   variants, and date range. The user can approve, edit, or cancel
   the plan through a **second human-in-the-loop pause**.
3. Retrieves real job postings from Adzuna through a LangChain tool
   and removes duplicate postings.
4. Automatically broadens the search if there are insufficient
   relevant postings, with a maximum of two retries.
5. Analyses job postings in parallel batches using LangGraph `Send`.
6. Computes salary statistics, skill frequencies, demand indicators,
   seniority distributions, and confidence levels using Python.
7. Generates a structured market brief in JSON and Markdown containing
   a summary, insights, recommendations, hiring outlook, and run notes.
8. Remembers currency, remote-work, and country preferences across
   executions within the same server process.
9. Handles external API failures through bounded retries, fallback
   models, and deterministic Python alternatives.

**Core design principle: the LLM handles judgement, extraction, and
language generation, while Python computes the reported statistics.**

---

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic and statistical analysis |
| LangGraph | Agent orchestration, state management, routing, and parallel execution |
| LangChain | LLM integration, structured output, and tool calling |
| Google Gemini | Request interpretation, search planning, skill extraction, and narrative generation |
| Adzuna Jobs API | Live job market data |
| Pydantic | Structured schemas and output validation |
| Streamlit | Interactive web interface |
| HTTPX | HTTP requests |
| Tenacity | Bounded retries and exponential backoff |
| Pytest | Automated testing |
| python-dotenv | Environment variable management |

---

## The Graph

The application uses a LangGraph `StateGraph` with typed shared state,
conditional routing, human-in-the-loop interrupts, and parallel
analysis workers.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
    __start__([<p>__start__</p>]):::first
    intake(intake)
    assess_clarity(assess_clarity)
    clarify(clarify)
    plan_search(plan_search)
    approve_plan(approve_plan)
    fetch_postings(fetch_postings)
    check_enough(check_enough)
    broaden_search(broaden_search)
    prepare_batches(prepare_batches)
    analyse_batch(analyse_batch)
    compute_stats(compute_stats)
    write_brief(write_brief)
    render(render)
    save_preferences(save_preferences)
    __end__([<p>__end__</p>]):::last
    __start__ --> intake;
    analyse_batch --> compute_stats;
    approve_plan -. &nbsp;end&nbsp; .-> __end__;
    approve_plan -.-> fetch_postings;
    assess_clarity -.-> clarify;
    assess_clarity -.-> plan_search;
    broaden_search --> fetch_postings;
    check_enough -.-> broaden_search;
    check_enough -.-> prepare_batches;
    clarify --> assess_clarity;
    compute_stats --> write_brief;
    fetch_postings --> check_enough;
    intake --> assess_clarity;
    plan_search --> approve_plan;
    prepare_batches -.-> analyse_batch;
    prepare_batches -.-> compute_stats;
    render --> save_preferences;
    write_brief --> render;
    save_preferences --> __end__;
    classDef default fill:#f2f0ff,line-height:1.2
    classDef first fill-opacity:0
    classDef last fill:#bfb6fc
```

The three main conditional routing decisions are:

- Clarify the request or proceed to search planning.
- Broaden the search or proceed to analysis.
- Approve the search plan or terminate the execution.

The graph also uses dynamic routing through LangGraph `Send` to
distribute posting batches across parallel analysis workers.

The graph diagram can be regenerated using:

```bash
python -m scout.graph
```

The generated diagram is stored in [docs/graph.md](docs/graph.md).

---

## Installation and Setup

The project was developed using **Python 3.12**.
Python 3.12 is recommended for reproducing the development environment.

### Windows (PowerShell)

```powershell
git clone https://github.com/R-Divyansh/talent-scout.git
cd talent-scout

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
python -m pip install -e .

Copy-Item .env.example .env
```

### Linux / macOS

```bash
git clone https://github.com/R-Divyansh/talent-scout.git
cd talent-scout

python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .

cp .env.example .env
```

### Environment Variables

Open `.env` and configure the following variables:

```env
ADZUNA_APP_ID=your_adzuna_app_id
ADZUNA_APP_KEY=your_adzuna_app_key

GOOGLE_API_KEY=your_gemini_api_key

GOOGLE_MODEL=gemini-3.5-flash-lite
GOOGLE_FALLBACK_MODEL=gemini-3.1-flash-lite
```

| Variable | Description |
|---|---|
| `ADZUNA_APP_ID` | Adzuna application ID from [Adzuna Developer Portal](https://developer.adzuna.com/) |
| `ADZUNA_APP_KEY` | Adzuna API key |
| `GOOGLE_API_KEY` | Gemini API key from [Google AI Studio](https://aistudio.google.com/) |
| `GOOGLE_MODEL` | Primary Gemini model |
| `GOOGLE_FALLBACK_MODEL` | Fallback Gemini model |

The configured Gemini models are:

- Primary: `gemini-3.5-flash-lite`
- Fallback: `gemini-3.1-flash-lite`

Model availability and API quotas can vary by account and may change
over time. The model names can be updated through environment
variables without changing the application code.

**Never commit `.env` or actual API credentials to GitHub.
The `.env.example` file contains placeholders only.**

---

## Run the Application

### Command-Line Interface

Run a clear hiring request:

```bash
python -m scout.cli "Data Analyst, Bangalore"
```

Run an ambiguous hiring request:

```bash
python -m scout.cli "Engineer, Texas"
```

Display additional computed statistics for debugging:

```bash
python -m scout.cli "Data Analyst, Bangalore" --debug
```

Skip the search plan approval pause:

```bash
python -m scout.cli "Data Analyst, Bangalore" --auto-approve
```

The `--auto-approve` option skips only search plan approval.
Clarification questions can still be asked when required.

### Streamlit Web Interface

```bash
python -m streamlit run app.py
```

Open:

http://localhost:8501

The web interface supports:

- Natural-language hiring requests.
- Interactive clarification questions.
- Search plan approval, editing, and cancellation.
- Live graph node progress.
- Saved user preferences.
- Generated market briefs.
- JSON and Markdown report downloads.
- Execution logs.

### Run Automated Tests

```bash
python -m pytest -q
```

Run the graph-level edge-case tests:

```bash
python -m pytest tests/test_edge_cases.py -v
```

Stop at the first failed test:

```bash
python -m pytest -q -x --tb=short
```

The automated tests mock external APIs and LLM responses, so they
do not require API credentials or consume external API quota.

---

## Human-in-the-Loop: Pause and Resume

The graph contains two human-in-the-loop checkpoints.

### 1. Clarification Pause

The `clarify` node asks questions when the hiring request lacks
important information.

For example:

```text
User: Engineer, Texas

Agent: What specific type of engineer are you looking for?
User: Software Engineer

Agent: Could you specify a city or region in Texas?
User: Austin
```

The graph resumes and reassesses the request before generating
a search plan.

Clarification is limited to two rounds. If the request remains
ambiguous, the agent records its assumptions and proceeds.

### 2. Search Plan Approval

The `approve_plan` node presents the proposed search plan before
retrieving job postings.

The user can:

- Approve the existing plan.
- Edit the location, country, title variants, or date range.
- Cancel the execution.

Edited plans are passed through Python validation and normalisation.
Invalid edits that fail validation are rejected and the original
plan is retained.

Cancellation routes the graph directly to `END`, preventing
unnecessary job retrieval and analysis.

### Implementation

Both pauses use LangGraph's `interrupt()` mechanism.

- `clarify` and `approve_plan` call `interrupt(payload)`.
- The checkpointer (`MemorySaver`) saves execution state under
  a unique `thread_id`.
- The payload contains a `kind` field identifying whether the
  frontend should display clarification questions or the plan form.
- The caller resumes execution using `Command(resume=answer)`
  with the same `thread_id`.
- The interrupted node restarts from its first line, so operations
  before the interrupt must be safe to repeat.

---

## Preference Memory

The application separates execution memory from user preference
memory.

| Component | Purpose |
|---|---|
| `MemorySaver` | Stores the execution state of individual graph threads |
| `InMemoryStore` | Stores reusable user preferences across graph executions |
| `thread_id` | Identifies a specific graph execution |
| `user_id` | Identifies a preference namespace |

Preferences are stored using the namespace:

```python
("preferences", user_id)
```

The application can remember:

- Preferred salary currency.
- Remote-work preference.
- Country preference.

Saved preferences are used as defaults when relevant information
is missing from the current request. Explicitly provided user
preferences take priority over remembered values.

When saved preferences are applied, the application records the
assumptions in the run notes.

Streamlit uses `st.cache_resource` to preserve the graph,
checkpointer, and Store across script reruns.

Both memory implementations are currently in-memory and lose
their contents when the server process restarts.

---

## Parallel Analysis and MapReduce

Job postings are divided into batches of up to 25 postings.

LangGraph `Send` distributes these batches to parallel
`analyse_batch` workers.

```mermaid
flowchart TD
    A[Retrieved job postings] --> B[Deduplication]
    B --> C[Prepare batches]
    C --> D1[Batch 1]
    C --> D2[Batch 2]
    C --> D3[Batch N]
    D1 --> E[Merge results using reducer]
    D2 --> E
    D3 --> E
    E --> F[Compute statistics]
    F --> G[Generate market brief]
```

Each batch extracts structured information such as:

- Posting relevance.
- Requested skills.
- Seniority requirements.

The worker results are combined through a state reducer before
statistical computation.

To control cost and latency:

- Each batch contains at most 25 postings.
- At most 400 postings are selected for LLM analysis.
- Title-relevant postings are prioritised when applying the cap.
- Parallel worker concurrency is bounded.
- The run notes indicate when the analysis cap is applied.

This architecture reduces context-window pressure and avoids
sending the entire posting collection to the LLM in one request.

---

## Where the Numbers Come From

The application separates LLM-generated interpretation from
deterministic statistical computation.

| Output | Computed by |
|---|---|
| Posting counts, recency, and top employers | Python (`stats.demand_summary`) |
| Median pay, middle 50% of pay, and salary disclosure | Python (`stats.salary_summary`) |
| Skill frequencies | Python, following LLM extraction and skill normalisation |
| Seniority distribution | Python, following LLM classification |
| Confidence tags | Python (`stats.confidence_level`) |
| Hiring outlook label | Python rubric (`stats.hiring_outlook`) |
| Summary and outlook explanation | LLM, followed by numerical grounding validation |

Skills are counted once per posting after applying an alias map
and validated LLM-based spelling-variant grouping.

The LLM-generated narrative is checked against the numerical
values in the computed facts. Unsupported numerical tokens
cause validation to fail and trigger another attempt.

If narrative generation or validation fails on both models,
a deterministic Python template generates the report.

This validation reduces numerical hallucinations but does not
guarantee that every generated statement is semantically correct
or that every extracted skill is accurate.

---

## Confidence Thresholds

`n` represents the number of postings supporting a particular
statistic.

`coverage` represents the proportion of relevant postings that
provide usable information for that statistic.

For example, salary coverage is the share of relevant postings
that disclose usable advertised salaries.

| Confidence | Rule | Interpretation |
|---|---|---|
| High | n >= 30 and coverage >= 50% | Relatively stronger evidence within the retrieved sample |
| Medium | n >= 10 and coverage >= 25% | Usable evidence, with appropriate caveats |
| Low | Anything else | Limited or directional evidence |

When the retrieved market evidence is thin, with fewer than
20 relevant postings, every insight receives Low confidence
and the summary explicitly describes the limited evidence.

These thresholds are transparent engineering judgement calls,
not statistically calibrated confidence intervals or guarantees
of representativeness.

---

## Hiring Outlook

The application uses a deterministic, demand-side scoring rubric
ranging from 0 to 6 points.

The score considers:

- Posting volume (up to 2 points).
- Number of distinct employers.
- Share of postings published within the last 14 days.
- Share of classified postings requesting senior or lead experience.
- Dispersion of advertised salaries.

| Score | Hiring outlook |
|---|---|
| 0–1 | Favourable |
| 2–3 | Competitive |
| 4–6 | Hard to fill |

When fewer than 20 relevant postings are available, the application
uses a Competitive outlook and explicitly reports that the evidence
is thin.

The hiring outlook is a **demand-side proxy**, not a direct measure
of recruitment difficulty.

The application does not have candidate supply, time-to-hire,
application volume, or vacancy duration data. Therefore, a
"Hard to fill" result represents strong demand-side signals
rather than proof of a labour shortage.

---

## Reliability and Failure Handling

The application is designed to degrade gracefully when external
services become unavailable.

### LLM Retry and Fallback Strategy

Structured LLM operations use the centralised
`invoke_structured()` wrapper.

```mermaid
flowchart TD
    A[Structured LLM request] --> B[Primary model: attempt 1]
    B -->|Failure| C[Primary model: attempt 2]
    C -->|Failure| D[Fallback model: attempt 1]
    D -->|Failure| E[Fallback model: attempt 2]
    E -->|Failure| F[Deterministic Python fallback]
    B -->|Success| G[Continue workflow]
    C -->|Success| G
    D -->|Success| G
    E -->|Success| G
    F --> G
```

The wrapper provides:

- Structured output validation.
- Bounded retry attempts.
- Fallback model selection.
- Failure notes.
- Optional additional validation of generated content.

When both models fail, individual nodes can use deterministic
alternatives.

| Operation | Fallback behaviour |
|---|---|
| Clarity assessment | Parse the role and location using comma-separated text |
| Search planning | Use a predefined country lookup and default search parameters |
| Search broadening | Expand the date range and geographical scope using fixed rules |
| Tool selection | Execute the search plan directly |
| Batch extraction | Record the failed batch without fabricating extracted information |
| Relevance analysis | Fall back to title matching when all LLM batch extraction fails |
| Narrative generation | Generate a report using Python templates |

The tool-calling LLM operation in `fetch_postings` is handled
separately from `invoke_structured`. If the model fails or returns
no usable tool calls, the application executes the search plan
directly.

Fallback usage is recorded in the run notes so that users can
distinguish normal LLM-assisted execution from degraded execution.

### Adzuna API Error Handling

HTTP requests use bounded retries with exponential backoff.

| Failure | Handling |
|---|---|
| HTTP 429 | Retry with exponential backoff |
| HTTP 5xx | Retry with exponential backoff |
| Network timeout | Retry |
| HTTP 401 | Report authentication failure without retrying the same request |
| Unsupported country | Reject without making an HTTP request |
| Empty result | Continue using the available evidence |
| Duplicate postings | Deduplicate before analysis |

Error messages are designed to avoid exposing API credentials
or credential-bearing request URLs.

### Bounded Execution

| Operation | Maximum |
|---|---|
| Clarification rounds | 2 |
| Search broadening retries | 2 |
| Structured LLM attempts | 2 per model |
| Adzuna HTTP attempts per page | 4 |
| Tool calls per fetch node execution | 4 |
| Postings per analysis batch | 25 |
| Postings selected for analysis | 400 |

These limits reduce the risk of infinite agent loops, excessive
API consumption, and uncontrolled execution.

---

## Automated Testing

The project includes a suite of 36 automated test cases covering
statistical calculations, graph routing, parallel execution,
human-in-the-loop decisions, and failure handling.

| Test file | Test cases |
|---|---:|
| `tests/test_stats.py` | 8 |
| `tests/test_routing.py` | 4 |
| `tests/test_edge_cases.py` | 12 |
| `tests/test_tools_and_llm.py` | 9 |
| `tests/test_salary_scenarios.py` | 3 |
| **Total** | **36** |

The test suite covers:

- Processing 500 retrieved postings with the 400-posting analysis cap.
- Parallel batching and result merging.
- Duplicate job postings.
- Niche roles and insufficient market evidence.
- Zero results and external API failures.
- Vague requests and bounded clarification.
- Search plan approval, editing, and cancellation.
- Invalid search plan edits.
- Missing and predicted salary information.
- Hourly salary normalisation.
- HTTP 429, 5xx, authentication errors, and timeouts.
- API key leakage prevention in tested error paths.
- Malformed LLM responses.
- Numerical hallucination validation.
- Primary model failure and fallback selection.
- Deterministic report generation.

The automated tests mock Gemini and Adzuna while executing the
actual graph and application logic.

This makes tests fast, repeatable, and independent of external
API quotas.

Mocked tests verify application behaviour under controlled
conditions. They do not establish the accuracy of real Gemini
responses, live API availability, or real-world extraction quality.

Separate live executions are used to demonstrate actual
integration behaviour.

---

## Sample Runs

The following sample reports were generated using the real agent
with live Gemini and Adzuna APIs.

### Sample Results

| Metric | Run 1: Clear Request | Run 2: Ambiguous Request |
|---|---|---|
| Original request | Data Analyst, Bangalore | Engineer, Texas |
| Resolved role | Data Analyst | Software Engineer |
| Resolved location | Bangalore, India | Austin, Texas, USA |
| Clarification rounds | 0 | 1 |
| Postings fetched | 98 | 98 |
| Postings analysed | 98 | 98 |
| Relevant postings | 43 | 89 |
| Distinct employers | 38 | 59 |
| Search period | 30 days | 30 days |
| Broadening retries | 0 | 0 |
| Postings disclosing pay | 3 | 16 |
| Salary disclosure | 7% | 18% |
| Median advertised salary | INR 1,600,000/year | USD 168,250/year |
| Hiring outlook | Hard to fill | Hard to fill |

### Run 1 — Clear Request

**Input:** `Data Analyst, Bangalore`

The agent proceeded without clarification, analysed 98 postings,
and identified 43 relevant postings.

The observed median advertised salary was INR 1,600,000 per year.
However, only three relevant postings disclosed usable salary
information. The application therefore reported "Pay unknown"
for its recommended salary band rather than presenting a
potentially misleading market-wide recommendation.

Extracted skills included SQL, Python, Power BI, PySpark, GIS,
and DAX.

Two initial batch-level Google API errors occurred during this
run. The retry mechanism recovered, and all 98 postings were
successfully analysed.

Sample files:

- [Market Brief (Markdown)](samples/run1_clear/brief.md)
- [Structured Market Brief (JSON)](samples/run1_clear/brief.json)
- [Clarification History](samples/run1_clear/questions.json)
- [Execution Log](samples/run1_clear/run_log.txt)

### Run 2 — Ambiguous Request

**Initial input:** `Engineer, Texas`

The agent paused and asked the following clarification questions:

| Question | User answer |
|---|---|
| What specific type of engineer are you looking for? | Software Engineer |
| Could you specify a city or region in Texas? | Austin |

**Resolved request:** `Software Engineer, Austin, Texas`

The agent resumed the existing graph execution and identified
89 relevant postings from 98 analysed postings.

The observed median advertised salary was USD 168,250 per year.
The middle 50% of disclosed salaries ranged from USD 135,000
to USD 191,000.

Only 16 relevant postings disclosed usable salaries, so the
salary insight was marked Low confidence.

Extracted skills included Java, Linux, Python, SaaS, C++, and
TypeScript.

Sample files:

- [Market Brief (Markdown)](samples/run2_ambiguous/brief.md)
- [Structured Market Brief (JSON)](samples/run2_ambiguous/brief.json)
- [Clarification History](samples/run2_ambiguous/questions.json)
- [Execution Log](samples/run2_ambiguous/run_log.txt)

These samples represent snapshots of the postings retrieved during
their respective executions, not comprehensive labour market
estimates.

The sample generator disables plan approval to focus on the
difference between clear and ambiguous requests. Plan approval
remains available in the CLI and Streamlit interface.

### Reproduce the Samples

```bash
python scripts/make_samples.py run1_clear "Data Analyst, Bangalore"

python scripts/make_samples.py run2_ambiguous "Engineer, Texas"
```

For the ambiguous request, answer the clarification questions
interactively.

The script saves:

- `brief.json`
- `brief.md`
- `questions.json`
- `run_log.txt`

Because the script uses live APIs, results may vary across
executions. Reusing an existing sample folder overwrites its
generated output files.

---

## Known Limitations

- **Sparse salary information.** Many postings do not disclose
  salaries. Adzuna-generated estimates (`salary_is_predicted`)
  are excluded from advertised salary statistics.

- **Salary disclosure bias.** Employers who disclose salaries
  may differ from employers who do not. The observed median
  may therefore be unrepresentative of the wider market.

- **Heuristic period detection.** Adzuna salaries are treated as
  annual unless sufficiently small values trigger hourly salary
  annualisation using 2,080 working hours per year. Monthly or
  daily salary figures are not automatically identified.

- **No currency conversion.** Salaries are reported using the
  relevant country's currency. A different requested currency
  is noted rather than converted.

- **Partial skill coverage.** Skills are extracted from Adzuna's
  description snippets instead of complete job advertisements.
  The LLM may miss skills or interpret descriptions incorrectly.

- **Skill normalisation.** Related skills or naming variants,
  such as C++ and C/C++, may remain separate when the alias map
  and LLM grouping do not combine them.

- **Title-match noise.** Initial relevance filtering uses title
  matching, which can be inaccurate for broad or specialised
  job titles.

- **Limited data coverage.** Adzuna coverage varies by location
  and country. Retrieved postings are not necessarily
  representative of the entire labour market.

- **Demand-only hiring outlook.** The outlook does not account
  for candidate supply, vacancy duration, or actual hiring
  outcomes.

- **In-memory persistence.** `MemorySaver` and `InMemoryStore`
  lose paused executions and saved preferences when the server
  process restarts.

- **CLI memory limitation.** Separate CLI executions use separate
  processes, so preferences are not retained across those runs.

- **Basic user isolation.** The Streamlit User ID identifies a
  preference namespace but is not an authenticated identity.
  Production deployment requires stronger user isolation.

- **Analysis cap.** At most 400 postings are selected for LLM
  analysis to control cost and execution time.

- **Limited deterministic fallbacks.** Python fallback parsing
  supports simple comma-separated requests and a small country
  lookup table. It cannot match the semantic capabilities of
  the LLM and may skip clarification for ambiguous requests.

- **Preference enforcement.** Remembering a remote-work
  preference does not guarantee that every retrieved posting
  satisfies that preference.

- **External API dependency.** Live retrieval and LLM-assisted
  analysis depend on API availability, model access, and rate
  limits.

- **Numerical validation limitations.** Checking numerical tokens
  against computed facts cannot detect every incorrect
  interpretation, relationship, or unsupported non-numerical
  claim.

---

## Rate Limits and Cost

Adzuna requests use exponential backoff for HTTP 429, server
errors, and network timeouts, with up to three retries after
the initial attempt and a maximum of three pages per tool call.

Parallel LLM batch workers are limited using LangGraph's
`max_concurrency` configuration to reduce rate-limit risk.

The default concurrency is 4. If frequent rate-limit errors
occur, reduce `max_concurrency` to 2 in the CLI, Streamlit
application, and sample generator as appropriate.

LLM usage depends on:

- Number of postings selected for analysis.
- Number of analysis batches.
- Clarification rounds.
- Search broadening attempts.
- Skill merging and narrative generation.
- Retry and fallback model usage.

The application limits each Streamlit browser session to five
runs as a basic quota protection mechanism.

This session limit can be bypassed by creating a new session.
It should not be treated as a production-grade rate limiter
or spending cap.

For public deployment, dedicated API credentials, enforceable
service quotas where available, and appropriate billing controls
are recommended.

---

## Deployment

The application is deployed using Streamlit Community Cloud.

**Live application:**

https://talent-market-scout-d.streamlit.app/

### Deployment Configuration

| Setting | Value |
|---|---|
| Repository | `R-Divyansh/talent-scout` |
| Branch | `main` |
| Application entry point | `app.py` |
| Recommended Python version | 3.12 |

Application credentials are configured through Streamlit Secrets
rather than committed environment files.

Example TOML configuration:

```toml
ADZUNA_APP_ID = "your_adzuna_app_id"
ADZUNA_APP_KEY = "your_adzuna_app_key"

GOOGLE_API_KEY = "your_gemini_api_key"

GOOGLE_MODEL = "gemini-3.5-flash-lite"
GOOGLE_FALLBACK_MODEL = "gemini-3.1-flash-lite"
```

The Streamlit application loads these secrets into environment
variables so the same backend implementation can be used locally
and in the deployed environment.

---

## Engineering Trade-offs

| Design decision | Benefit | Trade-off |
|---|---|---|
| Python-based statistical computation | Transparent and testable numerical results | More implementation effort than LLM-only analysis |
| Parallel batches of 25 postings | Reduced context-window pressure | Additional LLM calls |
| Fixed hiring outlook rubric | Explainable and repeatable classification | Limited representation of real hiring difficulty |
| In-memory checkpointing and Store | Simple implementation and deployment | State is lost after restart |
| Deterministic Python fallbacks | Continued execution during LLM failures | Reduced semantic understanding |
| Human-in-the-loop approval | Greater user control | Additional interaction before execution |
| Analysis cap | Controlled processing costs | Some retrieved postings may not be analysed |
| Mocked automated tests | Fast and reproducible tests | Cannot measure real LLM extraction accuracy |
| Confidence thresholds | Transparent evidence limitations | Heuristic rather than statistically calibrated |

---

## Project Structure

```text
talent-scout/
│
├── src/
│   └── scout/
│       ├── __init__.py
│       ├── state.py
│       ├── schemas.py
│       ├── llm.py
│       ├── tools.py
│       ├── nodes.py
│       ├── analysis.py
│       ├── stats.py
│       ├── brief.py
│       ├── render.py
│       ├── graph.py
│       └── cli.py
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_stats.py
│   ├── test_routing.py
│   ├── test_edge_cases.py
│   ├── test_tools_and_llm.py
│   └── test_salary_scenarios.py
│
├── scripts/
│   └── make_samples.py
│
├── samples/
│   ├── run1_clear/
│   │   ├── brief.json
│   │   ├── brief.md
│   │   ├── questions.json
│   │   └── run_log.txt
│   │
│   └── run2_ambiguous/
│       ├── brief.json
│       ├── brief.md
│       ├── questions.json
│       └── run_log.txt
│
├── docs/
│   ├── graph.md
│   └── WRITEUP.md
│
├── app.py
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
└── README.md
```

### Core Modules

| Module | Responsibility |
|---|---|
| `state.py` | Typed graph state and reducers |
| `schemas.py` | Pydantic models and structured output schemas |
| `llm.py` | Gemini configuration, retries, and fallback models |
| `tools.py` | Adzuna integration, HTTP retries, and deduplication |
| `nodes.py` | Intake, clarification, planning, retrieval, approval, and routing |
| `analysis.py` | Batch preparation, parallel extraction, and analysis orchestration |
| `stats.py` | Deterministic statistics and hiring outlook calculations |
| `brief.py` | Market brief construction and numerical grounding |
| `render.py` | Markdown report rendering |
| `graph.py` | LangGraph workflow construction |
| `cli.py` | Interactive command-line interface |
| `app.py` | Streamlit web interface |
| `make_samples.py` | Live sample generation and execution logging |

---

## Future Improvements

- Introduce persistent SQLite or PostgreSQL-backed checkpointing
  and preference storage.
- Add authenticated user identities and stronger preference isolation.
- Retrieve complete job advertisements where permitted.
- Introduce exchange-rate-based currency conversion.
- Improve salary period detection and skill normalisation.
- Build a hand-labelled evaluation dataset to measure relevance
  classification and skill extraction accuracy.
- Calibrate confidence thresholds using empirical evaluation.
- Incorporate candidate supply and external labour market datasets.
- Add stronger server-side rate limiting, quota management,
  and execution monitoring.
- Expand automated integration coverage for preference persistence
  and both interrupts within a single execution.