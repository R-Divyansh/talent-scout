"""The graph's shared memory: ONE typed dict that every node reads and writes.

A node returns only the keys it changes. LangGraph merges them into the state.
By default a returned key REPLACES the old value. Fields annotated with a
reducer (operator.add) are APPENDED to instead.
"""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- Intake (Step 1) ----
    request: str            # the raw text the user typed
    role: str               # job title the LLM understood
    location: str           # location as the user said it
    seniority: str          # optional detail, '' if unknown
    remote: str             # optional detail: remote / onsite / hybrid / ''
    currency: str           # optional detail, '' if unknown

    # ---- Clarification (Step 2) ----
    is_clear: bool                      # routing flag read by route_after_clarity_check
    clarifying_questions: list[str]     # questions for the CURRENT round (replaced each round)
    # History of answers. Each entry pairs the question with its answer, so it
    # is self-contained. The reducer appends across rounds.
    clarifying_answers: Annotated[list[str], operator.add]
    clarify_rounds: int                 # how many pauses so far (capped at 2)

    # ---- Search (Step 3) ----
    # SearchPlan stored as a plain dict (plan.model_dump()). Plain dicts
    # serialise safely in the checkpointer; rebuild with SearchPlan(**d).
    search_plan: dict
    postings: list[dict]        # deduped postings; REPLACED each fetch with the merged list
    retry_count: int            # broaden retries used so far (max 2)
    relevant_count: int         # postings whose title matches the role
    enough_postings: bool       # routing flag read by route_after_check

    # ---- Analysis and output (Steps 4-5) ----
    batches: list[list[dict]]
    batch_results: Annotated[list[dict], operator.add]
    stats: dict
    brief: dict
    brief_markdown: str

    # ---- Bookkeeping ----
    run_notes: Annotated[list[str], operator.add]   # human-readable log, appended by every node
    errors: Annotated[list[str], operator.add]      # tool/API problems, appended
    # ---- Phase 3 ----
    user_id: str
    preferences: dict
    require_plan_approval: bool
    plan_approved: bool