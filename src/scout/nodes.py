"""Node functions + routing functions.

A node: takes the state, does ONE job, returns a dict of the keys it changed.
A router: takes the state, returns the NAME of the next step. It never changes state.
"""
from collections import Counter

from langgraph.types import interrupt

from .llm import get_llm
from .schemas import ClarityCheck, SearchPlan
from .state import ScoutState
from .tools import SUPPORTED_COUNTRIES, dedupe_postings, is_title_relevant, search_jobs

# ---- Tunable constants (explained in the README later) ----
MAX_CLARIFY_ROUNDS = 2        # at most 2 pauses, then proceed with assumptions
MAX_BROADEN_RETRIES = 2       # the spec: broaden at most twice
MIN_RELEVANT_POSTINGS = 20    # fewer relevant postings than this triggers a broaden
MAX_TOOL_CALLS = 4            # safety cap on tool calls per fetch round

# ======================= PROMPTS =======================

CLARITY_PROMPT = """You are the intake step of a hiring-market research agent.
Decide whether the hiring request is specific enough to search a jobs board.

CLEAR: it names a specific occupation (e.g. 'Data Analyst') AND a location a job board can search
(a city, or a clearly named state or country).
NOT CLEAR: the role spans several professions (e.g. 'Engineer'), the location is missing or too
vague, or an earlier answer was vague (e.g. 'anything', 'whatever').

Rules:
- Ask at most 3 questions, and only ones that change the search. Offer concrete options.
- Never ask about optional details (seniority, remote, currency). Fill them only if stated.
- If is_clear is true, questions must be an empty list.
- In 'assumptions', list what you would assume if the user cannot clarify further.

Hiring request: {request}

Clarifications so far (question -> answer):
{history}
"""

PLAN_PROMPT = """Create a search plan for the Adzuna jobs API.

Role: {role}
Location: {location}
Seniority: {seniority}
Remote preference: {remote}

Rules:
- country: Adzuna code. Examples: Bangalore -> in, Texas -> us, London -> gb, Toronto -> ca, Sydney -> au.
- where: the location formatted simply, e.g. 'Bangalore' or 'Texas'.
- title_variants: 1 to 3 titles, the exact role first, then close synonyms.
- max_days_old: 30. target_postings: 100.
"""

BROADEN_PROMPT = """Our job search returned too few relevant postings. Produce a BROADER plan.

Role: {role}
Location: {location}
Previous plan: {plan}
Relevant postings found so far: {found}
This is broadening attempt number {attempt} of 2.

Attempt 1: widen the date range (e.g. 90 days) and add more title synonyms.
Attempt 2: also widen the location (city -> state or region -> whole country) and use more general titles.
Keep the same country code unless the location itself moved.
"""

FETCH_PROMPT = """You have one tool: search_jobs. Make tool calls only. Do not write any text.

Search plan: {plan}

Call search_jobs once for EACH title in title_variants (at most {max_calls} calls), using:
what = that title, where = plan.where, country = plan.country,
max_days_old = plan.max_days_old, pages = 2.
"""

# ======================= NODES =======================


def intake(state: ScoutState) -> dict:
    """Step 1: start a clean run. Only sets starting values; no LLM call."""
    request = state["request"].strip()
    return {
        "clarify_rounds": 0,
        "retry_count": 0,
        "postings": [],
        "run_notes": [f"Request received: '{request}'"],
    }


def assess_clarity(state: ScoutState) -> dict:
    """Step 2a: the LLM extracts role and location and decides whether the request is clear.

    Called again after each clarification, so a vague answer is caught.
    """
    history = "\n".join(state.get("clarifying_answers", [])) or "(none)"
    prompt = CLARITY_PROMPT.format(request=state["request"], history=history)
    result: ClarityCheck = get_llm().with_structured_output(ClarityCheck).invoke(prompt)

    questions = [q.strip() for q in result.questions if q.strip()][:3]   # enforce the 1-3 limit in code
    # If the LLM says "not clear" but gives no question, we cannot ask anything, so proceed.
    is_clear = result.is_clear or not questions

    notes = []
    rounds = state.get("clarify_rounds", 0)
    # We are about to proceed (clear, or out of clarification rounds): log assumptions.
    if is_clear or rounds >= MAX_CLARIFY_ROUNDS:
        if not result.is_clear:
            notes.append("Request still vague after clarification; proceeding with assumptions.")
        notes += [f"Assumption: {a}" for a in result.assumptions]

    return {
        "role": result.role,
        "location": result.location,
        "seniority": result.seniority,
        "remote": result.remote,
        "currency": result.currency,
        "is_clear": is_clear,
        "clarifying_questions": [] if is_clear else questions,
        "run_notes": notes,
    }


def clarify(state: ScoutState) -> dict:
    """Step 2b: PAUSE the graph and ask the user.

    interrupt() saves the state to the checkpointer and stops the run.
    Later, Command(resume=answers) restarts THIS node from the top, and this
    time interrupt() returns the answers instead of pausing.
    So nothing before interrupt() may have side effects (it runs twice).
    """
    questions = state["clarifying_questions"]
    answers = interrupt({"questions": questions, "round": state.get("clarify_rounds", 0) + 1})

    if isinstance(answers, str):          # tolerate a single string answer
        answers = [answers]
    answers = list(answers) + [""] * (len(questions) - len(answers))   # pad missing answers

    pairs = [f"{q} -> {a.strip() or '(no answer)'}" for q, a in zip(questions, answers)]
    return {
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "clarifying_answers": pairs,                                   # reducer appends
        "run_notes": [f"Asked: {q} | Answered: {a.strip() or '(no answer)'}" for q, a in zip(questions, answers)],
    }


def _clean_plan(plan: SearchPlan, state: ScoutState) -> tuple[dict, list[str]]:
    """Validate the LLM's plan in Python. Never trust the model blindly."""
    notes = []
    data = plan.model_dump()
    data["country"] = data["country"].lower().strip()
    if data["country"] not in SUPPORTED_COUNTRIES:
        notes.append(f"Plan used unsupported country '{data['country']}'; fell back to 'us'.")
        data["country"] = "us"
    variants = [v.strip() for v in data["title_variants"] if v.strip()][:3]
    data["title_variants"] = variants or [state["role"]]
    data["max_days_old"] = max(1, min(int(data["max_days_old"]), 365))
    return data, notes


def plan_search(state: ScoutState) -> dict:
    """Step 3a: the LLM drafts the search plan (country code, location format, title variants)."""
    prompt = PLAN_PROMPT.format(
        role=state["role"], location=state["location"],
        seniority=state.get("seniority") or "not stated", remote=state.get("remote") or "not stated",
    )
    plan = get_llm().with_structured_output(SearchPlan).invoke(prompt)
    data, notes = _clean_plan(plan, state)
    return {"search_plan": data, "run_notes": notes + [f"Search plan: {data}"]}


def fetch_postings(state: ScoutState) -> dict:
    """Step 3b: the MODEL chooses the tool arguments (bind_tools); Python runs the tools.

    One round of tool calls only. The retry loop lives in the graph, not here.
    """
    plan = SearchPlan(**state["search_plan"])
    llm_with_tools = get_llm().bind_tools([search_jobs])
    ai_message = llm_with_tools.invoke(
        FETCH_PROMPT.format(plan=plan.model_dump_json(), max_calls=MAX_TOOL_CALLS)
    )
    calls = [c["args"] for c in ai_message.tool_calls][:MAX_TOOL_CALLS]

    notes = []
    if not calls:   # the model answered in text instead of calling the tool: do it ourselves
        notes.append("Model made no tool calls; using the plan's defaults directly.")
        calls = [
            {"what": v, "where": plan.where, "country": plan.country,
             "max_days_old": plan.max_days_old, "pages": 2}
            for v in plan.title_variants
        ]

    new_postings, errors = [], []
    for args in calls:
        args.setdefault("country", plan.country)        # safety net if the model forgot it
        result = search_jobs.invoke(args)                # runs the @tool with the model's arguments
        new_postings += result["postings"]
        if result["error"]:
            errors.append(f"search_jobs({args.get('what')!r}): {result['error']}")

    merged = dedupe_postings(state.get("postings", []) + new_postings)
    notes.append(
        f"Fetch round {state.get('retry_count', 0) + 1}: {len(calls)} tool call(s), "
        f"{len(new_postings)} postings returned, {len(merged)} unique in total."
    )
    return {"postings": merged, "errors": errors, "run_notes": notes}


def check_enough(state: ScoutState) -> dict:
    """Step 3c: count title-relevant postings and set the enough_postings flag."""
    plan = SearchPlan(**state["search_plan"])
    variants = plan.title_variants + [state["role"]]
    relevant = [p for p in state["postings"] if is_title_relevant(p, variants)]
    return {
        "relevant_count": len(relevant),
        "enough_postings": len(relevant) >= MIN_RELEVANT_POSTINGS,
    }


def broaden_search(state: ScoutState) -> dict:
    """Step 3d: ask the LLM for a wider plan and count the retry."""
    attempt = state.get("retry_count", 0) + 1
    prompt = BROADEN_PROMPT.format(
        role=state["role"], location=state["location"],
        plan=state["search_plan"], found=state.get("relevant_count", 0), attempt=attempt,
    )
    plan = get_llm().with_structured_output(SearchPlan).invoke(prompt)
    data, notes = _clean_plan(plan, state)
    return {
        "search_plan": data,
        "retry_count": attempt,
        "run_notes": notes + [f"Broadened search (attempt {attempt}/{MAX_BROADEN_RETRIES}): {data['rationale']}"],
    }


# ---- PHASE 1 PLACEHOLDERS: analyse / write_brief / render are replaced in Phase 2 ----

def analyse(state: ScoutState) -> dict:
    """Placeholder: only simple Python counts. Phase 2 adds batching, salary stats and skills."""
    plan = SearchPlan(**state["search_plan"])
    variants = plan.title_variants + [state["role"]]
    relevant = [p for p in state["postings"] if is_title_relevant(p, variants)]
    employers = Counter(p["company"] for p in relevant if p["company"])
    return {"stats": {
        "postings_fetched": len(state["postings"]),
        "relevant_postings": len(relevant),
        "top_employers": employers.most_common(5),
    }}


def write_brief(state: ScoutState) -> dict:
    """Placeholder brief. It already follows the honesty rule: say so when evidence is thin."""
    s = state["stats"]
    summary = (f"Found {s['relevant_postings']} relevant postings for "
               f"{state['role']} in {state['location']}.")
    notes = []
    if not state.get("enough_postings"):
        summary += " This is below our evidence threshold, so treat everything as directional only."
        notes.append(f"Continued with only {s['relevant_postings']} relevant postings after "
                     f"{state.get('retry_count', 0)} broadening retries.")
    return {"brief": {"summary": summary, "top_employers": s["top_employers"]}, "run_notes": notes}


def render(state: ScoutState) -> dict:
    """Placeholder renderer. Phase 2 renders the full MarketBrief."""
    brief = state["brief"]
    lines = [f"# Market brief: {state['role']}, {state['location']}", "", brief["summary"], "", "## Top employers"]
    lines += [f"- {name}: {n} postings" for name, n in brief["top_employers"]] or ["- none found"]
    lines += ["", "## Run notes"] + [f"- {n}" for n in state["run_notes"]]
    if state.get("errors"):
        lines += ["", "## Errors"] + [f"- {e}" for e in state["errors"]]
    return {"brief_markdown": "\n".join(lines)}


# ======================= ROUTERS (used as conditional edges) =======================

def route_after_clarity_check(state: ScoutState) -> str:
    """Decision 1: ask the user, or go plan the search?"""
    if not state["is_clear"] and state.get("clarify_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "plan_search"


def route_after_check(state: ScoutState) -> str:
    """Decision 2: enough postings -> analyse. Too few and retries left -> broaden and fetch again."""
    if state["enough_postings"] or state.get("retry_count", 0) >= MAX_BROADEN_RETRIES:
        return "analyse"
    return "broaden_search"