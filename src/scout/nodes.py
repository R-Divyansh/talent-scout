"""Node functions + routing functions.

A node: takes the state, does ONE job, returns a dict of the keys it changed.
A router: takes the state, returns the NAME of the next step. It never changes state.
"""

from langgraph.types import interrupt
from langgraph.store.base import BaseStore
from .llm import get_llm, invoke_structured
from .schemas import ClarityCheck, SearchPlan
from .state import ScoutState
from .tools import SUPPORTED_COUNTRIES, dedupe_postings, is_title_relevant, search_jobs

# ---- Tunable constants (explained in the README later) ----
MAX_CLARIFY_ROUNDS = 2        # at most 2 pauses, then proceed with assumptions
MAX_BROADEN_RETRIES = 2       # the spec: broaden at most twice
MIN_RELEVANT_POSTINGS = 20    # fewer relevant postings than this triggers a broaden
MAX_TOOL_CALLS = 4            # safety cap on tool calls per fetch round

# Tiny lookup used ONLY when the LLM is unavailable.
COUNTRY_HINTS = {
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "pune": "in",
    "india": "in",
    "texas": "us",
    "new york": "us",
    "california": "us",
    "london": "gb",
    "toronto": "ca",
    "sydney": "au",
}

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
- If the location could belong to several countries, prefer this country code: {default_country}.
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


def intake(state: ScoutState, *, store: BaseStore) -> dict:
    """Step 1: start a clean run and load this user's saved preferences."""
    request = state["request"].strip()
    user_id = state.get("user_id") or "default"

    item = store.get(("preferences", user_id), "prefs")
    prefs = item.value if item else {}

    notes = [f"Request received: '{request}'"]

    if prefs:
        notes.append(
            f"Loaded saved preferences for '{user_id}': {prefs}"
        )

    return {
        "clarify_rounds": 0,
        "retry_count": 0,
        "postings": [],
        "preferences": prefs,
        "run_notes": notes
    }

def _fallback_clarity(request: str) -> ClarityCheck:
    """No LLM: text before the first comma = role, the rest = location."""
    parts = [p.strip() for p in request.split(",") if p.strip()]
    return ClarityCheck(
        is_clear=True, reasoning="LLM unavailable; split the request at the first comma.",
        role=parts[0] if parts else request, location=", ".join(parts[1:]),
        seniority="", remote="", currency="", questions=[],
        assumptions=["The clarity check was unavailable, so the text before the first comma was taken "
                     "as the role and the rest as the location."],
    )


def _fallback_plan(state: ScoutState) -> tuple[SearchPlan, list[str]]:
    """No LLM: build a plain plan in Python. Country comes from a small lookup, then saved preferences, then 'us'."""
    location = state.get("location") or ""
    country = next((c for hint, c in COUNTRY_HINTS.items() if hint in location.lower()), None)
    notes = []
    if not country:
        country = state.get("preferences", {}).get("country") or "us"
        notes.append(f"Assumption: country not recognised from '{location}'; assumed '{country}'.")
    plan = SearchPlan(country=country, where=location, title_variants=[state["role"]], max_days_old=30,
                      target_postings=100, rationale="Default plan built in Python because the LLM was unavailable.")
    return plan, notes


def _widen_plan(plan: dict, attempt: int) -> SearchPlan:
    """No LLM: fixed widening rules. Attempt 1: 90 days. Attempt 2: also drop the location (whole country)."""
    data = dict(plan)
    data["max_days_old"] = max(int(data["max_days_old"]), 90)
    if attempt >= 2:
        data["where"] = ""
    data["rationale"] = f"Fixed-rule widening (attempt {attempt}) because the LLM was unavailable."
    return SearchPlan(**data)

def assess_clarity(state: ScoutState) -> dict:
    """Step 2a: the LLM extracts role and location and decides whether the request is clear.

    Called again after each clarification, so a vague answer is caught.
    If both models fail, we parse the request ourselves and carry on.
    """
    history = "\n".join(state.get("clarifying_answers", [])) or "(none)"
    prompt = CLARITY_PROMPT.format(request=state["request"], history=history)
    result, llm_notes = invoke_structured(ClarityCheck, prompt)
    if result is None:
        llm_notes.append("LLM clarity check unavailable on both models; parsed the request by comma instead.")
        result = _fallback_clarity(state["request"])

    questions = [q.strip() for q in result.questions if q.strip()][:3]
    is_clear = result.is_clear or not questions

    prefs = state.get("preferences", {})
    remote = result.remote or prefs.get("remote", "")
    currency = result.currency or prefs.get("currency", "")

    notes = list(llm_notes)
    rounds = state.get("clarify_rounds", 0)
    if is_clear or rounds >= MAX_CLARIFY_ROUNDS:
        if not result.is_clear:
            notes.append("Request still vague after clarification; proceeding with assumptions.")
        notes += [f"Assumption: {a}" for a in result.assumptions]
        if remote and not result.remote:
            notes.append(f"Assumption: used your saved remote preference '{remote}'.")
        if currency and not result.currency:
            notes.append(f"Assumption: used your saved currency preference '{currency}'.")

    return {
        "role": result.role, "location": result.location, "seniority": result.seniority,
        "remote": remote, "currency": currency,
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
    answers = interrupt({"kind": "questions", "questions": questions,
                         "round": state.get("clarify_rounds", 0) + 1})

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
    """Step 3a: the LLM drafts the search plan. If it fails twice on both models, Python builds a default plan."""
    prompt = PLAN_PROMPT.format(
        role=state["role"], location=state["location"],
        seniority=state.get("seniority") or "not stated", remote=state.get("remote") or "not stated",
        default_country=state.get("preferences", {}).get("country") or "none",
    )
    result, llm_notes = invoke_structured(SearchPlan, prompt)
    extra: list[str] = []
    if result is None:
        result, extra = _fallback_plan(state)
        llm_notes.append("LLM search planning unavailable; used a default plan built in Python.")
    data, notes = _clean_plan(result, state)
    return {"search_plan": data, "run_notes": llm_notes + extra + notes + [f"Search plan: {data}"]}


def fetch_postings(state: ScoutState) -> dict:
    """Step 3b: the MODEL chooses the tool arguments (bind_tools); Python runs the tools.

    One round of tool calls only. The retry loop lives in the graph, not here.
    """
    plan = SearchPlan(**state["search_plan"])
    notes = []

    try:
        llm_with_tools = get_llm().bind_tools([search_jobs])
        ai_message = llm_with_tools.invoke(
            FETCH_PROMPT.format(
                plan=plan.model_dump_json(),
                max_calls=MAX_TOOL_CALLS
            )
        )
        calls = [c["args"] for c in ai_message.tool_calls][:MAX_TOOL_CALLS]

    except Exception as exc:
        calls = []
        notes.append(
            f"LLM tool-calling failed ({type(exc).__name__}); "
            "using the plan's defaults directly."
        )

    if not calls:
        notes.append(
            "Model made no usable tool calls; "
            "using the plan's defaults directly."
        )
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
    """Step 3d: ask the LLM for a wider plan (fixed rules if it fails) and count the retry."""
    attempt = state.get("retry_count", 0) + 1
    prompt = BROADEN_PROMPT.format(
        role=state["role"], location=state["location"],
        plan=state["search_plan"], found=state.get("relevant_count", 0), attempt=attempt,
    )
    result, llm_notes = invoke_structured(SearchPlan, prompt)
    if result is None:
        result = _widen_plan(state["search_plan"], attempt)
        llm_notes.append("LLM broadening unavailable; widened the plan with fixed rules in Python.")
    data, notes = _clean_plan(result, state)
    return {
        "search_plan": data,
        "retry_count": attempt,
        "run_notes": llm_notes + notes + [f"Broadened search (attempt {attempt}/{MAX_BROADEN_RETRIES}): {data['rationale']}"],
    }


def approve_plan(state: ScoutState) -> dict:
    """SECOND PAUSE: show the search plan; the user approves, edits, or cancels.

    Resume value: {"approved": bool, "edits": {field: new_value}}.
    Like clarify(), this node re-runs from the top on resume, so everything before
    interrupt() must be free of side effects.
    """
    if not state.get("require_plan_approval", True):
        return {"plan_approved": True, "run_notes": ["Plan approval skipped (auto-approve)."]}

    plan = state["search_plan"]
    decision = interrupt({"kind": "plan", "plan": plan})

    if decision is True:                       # tolerate a bare "yes"
        decision = {"approved": True, "edits": {}}
    if not isinstance(decision, dict) or not decision.get("approved", False):
        return {"plan_approved": False, "run_notes": ["User cancelled the run at plan approval."]}

    edits = decision.get("edits") or {}
    if not edits:
        return {"plan_approved": True, "run_notes": ["User approved the search plan as drafted."]}

    # Apply only known fields, then re-validate in Python. User input is untrusted too.
    merged = {**plan, **{k: v for k, v in edits.items() if k in plan}}
    if isinstance(merged["title_variants"], str):          # CLI sends "a, b, c"
        merged["title_variants"] = [v.strip() for v in merged["title_variants"].split(",")]
    try:
        cleaned, notes = _clean_plan(SearchPlan(**merged), state)
    except (ValueError, TypeError) as exc:                  # pydantic's ValidationError is a ValueError
        return {"plan_approved": True,
                "run_notes": [f"User edits were rejected ({type(exc).__name__}); kept the original plan."]}
    return {"search_plan": cleaned, "plan_approved": True,
            "run_notes": notes + [f"User edited the search plan: {sorted(edits)}"]}


def save_preferences(state: ScoutState, *, store: BaseStore) -> dict:
    """Last node: remember currency / remote / country for next time (long-term memory)."""
    user_id = state.get("user_id") or "default"
    ns = ("preferences", user_id)
    old = store.get(ns, "prefs")
    prefs = dict(old.value) if old else {}
    new = {"currency": state.get("currency", ""), "remote": state.get("remote", ""),
           "country": state["search_plan"]["country"]}
    prefs.update({k: v for k, v in new.items() if v})      # never overwrite with empty values
    store.put(ns, "prefs", prefs)
    return {"run_notes": [f"Saved preferences for '{user_id}': {prefs}"]}


# ======================= ROUTERS (used as conditional edges) =======================

def route_after_clarity_check(state: ScoutState) -> str:
    """Decision 1: ask the user, or go plan the search?"""
    if not state["is_clear"] and state.get("clarify_rounds", 0) < MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "plan_search"


def route_after_check(state: ScoutState) -> str:
    """Decision 2: enough postings -> prepare batches. Too few and retries left -> broaden and fetch again."""
    if state["enough_postings"] or state.get("retry_count", 0) >= MAX_BROADEN_RETRIES:
        return "prepare_batches"
    return "broaden_search"

def route_after_approval(state: ScoutState) -> str:
    """Decision 3: approved -> fetch; cancelled -> end."""
    return "fetch_postings" if state.get("plan_approved", True) else "end"