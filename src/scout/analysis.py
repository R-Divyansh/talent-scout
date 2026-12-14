"""Phase 2 nodes: batch the postings, fan out with Send, compute stats in Python, write the brief."""
from langgraph.types import Send

from .brief import (build_insights, build_recommendations, build_run_notes, check_grounded,
                    facts_text, fallback_narrative)
from .llm import invoke_structured
from .nodes import MIN_RELEVANT_POSTINGS
from .render import render_markdown
from .schemas import BatchExtract, HiringOutlook, MarketBrief, Narrative, SearchPlan, SkillMerge
from .state import ScoutState
from .stats import (CURRENCY_BY_COUNTRY, count_skills, demand_summary, hiring_outlook,
                    leftover_skill_counts, most_common_title, salary_summary, seniority_summary)
from .tools import is_title_relevant

BATCH_SIZE = 25                # postings per LLM call
MAX_POSTINGS_ANALYSED = 400    # hard cap on cost; title-relevant postings are analysed first
MAX_LEFTOVER_SKILLS = 60       # size of the LLM skill-merge list

BATCH_PROMPT = """You extract facts from job postings for a labour-market study.
Target role: {role}

Return exactly ONE item per posting below, in any order. For each:
- ref: the posting's ref exactly as shown (P1, P2, ...).
- is_relevant: true only if the job is genuinely a '{role}' job (any seniority). False if it is a different
  profession, or the role is only mentioned in passing.
- skills: up to 12 specific skills, tools, technologies or credentials NAMED in the posting (e.g. 'SQL', 'Power BI').
  No soft skills and no generic words. Empty list if none are named.
- seniority: intern, junior, mid, senior, lead, or unknown. Judge from the title and text.
Do not count or summarise anything. Do not invent postings.

POSTINGS:
{postings}
"""

MERGE_PROMPT = """Below are skill names extracted from job postings. Group names that are spelling variants,
abbreviations or near-duplicates of the SAME skill (e.g. 'data visualisation' and 'data visualization').
Do NOT group different skills (e.g. 'SQL' and 'MySQL'). Output only groups with 2 or more variants.
Copy variants exactly from the list. canonical = the clearest name.

SKILLS:
{skills}
"""

NARRATIVE_PROMPT = """You write the text parts of a hiring-market brief for a customer success manager.
Use ONLY the facts below. Copy numbers exactly as written. Never round, convert, add or invent a number.

Hiring outlook (already decided, do not change it): {label}
{thin_note}
FACTS:
{facts}

Write:
- summary: 2 to 3 sentences about the market for this role and location.
- outlook_reason: ONE sentence explaining why the outlook is '{label}', based on the signals above.
"""


# ======================= NODES =======================

def prepare_batches(state: ScoutState) -> dict:
    """Give every posting an id, put title-relevant ones first, cap the total, split into batches."""
    plan = SearchPlan(**state["search_plan"])
    variants = plan.title_variants + [state["role"]]
    postings = [dict(p, id=p["id"] or f"gen-{i}") for i, p in enumerate(state["postings"])]
    ordered = sorted(postings, key=lambda p: not is_title_relevant(p, variants))   # stable: relevant first
    chosen = ordered[:MAX_POSTINGS_ANALYSED]
    batches = [chosen[i:i + BATCH_SIZE] for i in range(0, len(chosen), BATCH_SIZE)]
    notes = [f"Analysing {len(chosen)} of {len(postings)} postings in {len(batches)} batch(es) of up to {BATCH_SIZE}."]
    if len(postings) > len(chosen):
        notes.append(f"Cost cap: {len(postings) - len(chosen)} least-relevant postings were not analysed.")
    return {"postings": postings, "batches": batches, "run_notes": notes}


def fan_out_batches(state: ScoutState):
    """Conditional edge using Send: one parallel analyse_batch call per batch (map step).

    Each Send carries its OWN input, so workers do not share state while they run.
    No batches (no postings at all) -> skip straight to compute_stats.
    """
    batches = state.get("batches", [])
    if not batches:
        return "compute_stats"
    return [Send("analyse_batch", {"batch": b, "role": state["role"], "batch_no": i, "total": len(batches)})
            for i, b in enumerate(batches, 1)]


def _posting_block(i: int, p: dict) -> str:
    return f"[P{i}] Title: {p['title']} | Company: {p['company']} | Location: {p['location']}\n{p['description'][:600]}\n"


def analyse_batch(payload: dict) -> dict:
    """ONE worker: the LLM extracts relevance, skills and seniority for one batch of postings.

    It returns a list; the operator.add reducer on `batch_results` merges all workers' lists (reduce step).
    """
    batch, label = payload["batch"], f"Batch {payload['batch_no']}/{payload['total']}"
    text = "\n".join(_posting_block(i, p) for i, p in enumerate(batch, 1))
    result, notes = invoke_structured(BatchExtract, BATCH_PROMPT.format(role=payload["role"], postings=text))
    run_notes = [f"{label}: {n}" for n in notes]
    if result is None:   # both models failed twice: record it and carry on, never crash
        return {"batch_results": [],
                "errors": [f"{label}: LLM extraction failed, so {len(batch)} postings were not analysed."],
                "run_notes": run_notes}

    by_ref = {f"P{i}": p for i, p in enumerate(batch, 1)}
    rows, seen = [], set()
    for item in result.items:
        ref = item.ref.strip().upper()
        if ref in by_ref and ref not in seen:          # ignore invented or repeated refs
            seen.add(ref)
            rows.append({"id": by_ref[ref]["id"], "is_relevant": item.is_relevant,
                         "skills": [s.strip() for s in item.skills if s.strip()][:12],
                         "seniority": item.seniority})
    if len(rows) < len(batch):
        run_notes.append(f"{label}: the model skipped {len(batch) - len(rows)} posting(s); they are not counted.")
    return {"batch_results": rows, "run_notes": run_notes}


def _merge_leftover_skills(skill_lists: list[list[str]]) -> tuple[dict, list[str]]:
    """LLM groups spelling variants the alias map did not know. Python validates the groups and does ALL the counting."""
    names = [k for k, _ in leftover_skill_counts(skill_lists).most_common(MAX_LEFTOVER_SKILLS)]
    if len(names) < 2:
        return {}, []
    result, notes = invoke_structured(SkillMerge, MERGE_PROMPT.format(skills="\n".join(f"- {n}" for n in names)))
    if result is None:
        return {}, notes + ["LLM skill-merge step skipped; only the alias map was used."]
    merge_map, allowed = {}, set(names)
    for g in result.groups:
        variants = [v.strip().lower() for v in g.variants if v.strip().lower() in allowed]   # drop invented variants
        if len(variants) >= 2 and g.canonical.strip():
            merge_map.update({v: g.canonical.strip() for v in variants})
    return merge_map, notes + [f"LLM skill merge grouped {len(merge_map)} spelling variants."]


def compute_stats(state: ScoutState) -> dict:
    """Every number in the brief is computed HERE, in Python, from the postings."""
    plan = SearchPlan(**state["search_plan"])
    country, postings = plan.country, state["postings"]
    currency = CURRENCY_BY_COUNTRY.get(country, "")
    extracts = {r["id"]: r for r in state.get("batch_results", [])}
    notes: list[str] = []

    if extracts:
        relevant = [p for p in postings if extracts.get(p["id"], {}).get("is_relevant")]
    else:   # every LLM batch failed: degrade to title matching instead of crashing
        variants = plan.title_variants + [state["role"]]
        relevant = [p for p in postings if is_title_relevant(p, variants)]
        notes.append("LLM analysis unavailable: fell back to title matching. No skill or seniority data.")

    skill_lists = [extracts[p["id"]]["skills"] for p in relevant if p["id"] in extracts and extracts[p["id"]]["skills"]]
    merge_map, merge_notes = _merge_leftover_skills(skill_lists)
    top_skills = count_skills(skill_lists, merge_map, top_n=10)

    sen = seniority_summary([extracts[p["id"]]["seniority"] for p in relevant if p["id"] in extracts])
    salary = salary_summary(relevant, country)
    demand = demand_summary(relevant)
    thin = len(relevant) < MIN_RELEVANT_POSTINGS
    spread = (salary["p75"] - salary["p25"]) / salary["median"] if salary["median"] else 0.0
    label, reasons = hiring_outlook(
        n_relevant=len(relevant), n_employers=demand["n_employers"], recent14=demand["recent14"],
        senior_share=sen["senior_share"], n_seniority_known=sen["n_known"],
        salary_spread=spread, n_salary=salary["n_used"], thin=thin)

    assumptions = [
        f"Pay is shown as advertised annual amounts in {currency or 'local currency'}; no currency conversion was applied.",
        "Salaries estimated by Adzuna (not stated by the employer) are excluded.",
    ]
    if salary["n_rescaled_hourly"]:
        assumptions.append(f"{salary['n_rescaled_hourly']} salary figures looked hourly and were multiplied by 2080 hours a year.")
    if salary["n_outliers_dropped"]:
        assumptions.append(f"{salary['n_outliers_dropped']} salary outliers were dropped (IQR rule).")
    if state.get("currency") and currency and state["currency"].upper() != currency:
        assumptions.append(f"You asked for {state['currency']}, but Adzuna reports in {currency}; no conversion was done.")

    stats = {
        "currency": currency, "days": plan.max_days_old, "thin": thin,
        "demand": {**demand, "n_relevant": len(relevant), "n_fetched": len(postings), "n_analysed": len(extracts)},
        "salary": salary,
        "skills": {"top": top_skills, "n_with_skills": len(skill_lists), "n_relevant": len(relevant)},
        "seniority": sen,
        "suggested_title": most_common_title(relevant, state["role"]),
        "outlook": {"label": label, "reasons": reasons},
        "assumptions": assumptions,
    }
    return {"stats": stats, "run_notes": notes + merge_notes}


def write_brief(state: ScoutState) -> dict:
    """Python builds insights and recommendations. The LLM only writes two pieces of prose, and we check its numbers."""
    stats = state["stats"]
    insights = build_insights(stats)
    facts = facts_text(insights, stats, state["role"], state["location"])

    def validate(n: Narrative) -> None:
        if not n.summary.strip() or not n.outlook_reason.strip():
            raise ValueError("empty text")
        check_grounded(n.summary, facts)
        check_grounded(n.outlook_reason, facts)

    thin_note = "WARNING: the evidence is thin, so say the findings are directional.\n" if stats["thin"] else ""
    prompt = NARRATIVE_PROMPT.format(label=stats["outlook"]["label"], thin_note=thin_note, facts=facts)
    narrative, notes = invoke_structured(Narrative, prompt, validate=validate)
    if narrative is None:
        notes.append("Narrative fell back to the Python template after the LLM failed validation.")
        narrative = fallback_narrative(stats, state["role"], state["location"])

    summary = narrative.summary.strip()
    if stats["thin"]:   # honesty rule enforced in code, not left to the prompt
        summary += (f" Evidence is thin: only {stats['demand']['n_relevant']} relevant postings were found after "
                    f"{state.get('retry_count', 0)} broadening retries, so treat this brief as directional only.")

    brief = MarketBrief(
        role=state["role"], location=state["location"], summary=summary, insights=insights,
        recommendations=build_recommendations(stats),
        hiring_outlook=HiringOutlook(label=stats["outlook"]["label"], reason=narrative.outlook_reason.strip()),
        run_notes=build_run_notes(state, stats, notes),
    )
    return {"brief": brief.model_dump(), "run_notes": notes}


def render(state: ScoutState) -> dict:
    return {"brief_markdown": render_markdown(MarketBrief(**state["brief"]))}