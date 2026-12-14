"""Builds the MarketBrief from computed stats. Statements with numbers are TEMPLATES filled from stats."""
import re

from .schemas import Insight, Narrative, Recommendation, RunNotes
from .stats import confidence_level

MIN_SALARY_N = 5   # fewer disclosed salaries than this: no salary band is suggested


def pct(x: float) -> str:
    return f"{x:.0%}"


def money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}".strip()


def build_insights(stats: dict) -> list[Insight]:
    thin = stats["thin"]
    d, s, k, sen = stats["demand"], stats["salary"], stats["skills"], stats["seniority"]
    cur, n = s["currency"], d["n_relevant"]
    out: list[Insight] = []

    text = f"{n} relevant postings were found (searched back {stats['days']} days)."
    if d["recent7"] is not None:
        text += f" {pct(d['recent7'])} were posted in the last 7 days and {pct(d['recent30'])} in the last 30 days."
    out.append(Insight(category="demand", statement=text, confidence=confidence_level(n, 1.0, thin), evidence_count=n))

    if d["top_employers"]:
        names = ", ".join(f"{name} ({c})" for name, c in d["top_employers"])
        out.append(Insight(category="demand",
                           statement=f"Top hiring employers: {names}. {d['n_employers']} distinct employers in total.",
                           confidence=confidence_level(n, 1.0, thin), evidence_count=n))

    out.append(Insight(
        category="compensation",
        statement=(f"{s['n_disclosed']} of {s['n_relevant']} relevant postings ({pct(s['disclosure_share'])}) disclose pay. "
                   f"{s['n_predicted_excluded']} more show only an estimated salary and were excluded."),
        confidence=confidence_level(s["n_relevant"], 1.0, thin), evidence_count=s["n_relevant"]))

    if s["n_used"] > 0:
        out.append(Insight(
            category="compensation",
            statement=(f"Median advertised pay is {money(s['median'], cur)} per year; the middle 50% of postings pay "
                       f"{money(s['p25'], cur)} to {money(s['p75'], cur)} (from {s['n_used']} postings with disclosed pay)."),
            confidence=confidence_level(s["n_used"], s["disclosure_share"], thin), evidence_count=s["n_used"]))

    if k["top"]:
        listing = ", ".join(f"{x['skill']} {pct(x['share'])}" for x in k["top"][:8])
        coverage = k["n_with_skills"] / k["n_relevant"] if k["n_relevant"] else 0.0
        out.append(Insight(
            category="skills",
            statement=f"Most requested skills (share of the {k['n_with_skills']} postings that name skills): {listing}.",
            confidence=confidence_level(k["n_with_skills"], coverage, thin), evidence_count=k["n_with_skills"]))

    if sen["n_known"] > 0:
        coverage = sen["n_known"] / n if n else 0.0
        out.append(Insight(
            category="demand",
            statement=f"{pct(sen['senior_share'])} of the {sen['n_known']} postings with a clear level ask for senior or lead experience.",
            confidence=confidence_level(sen["n_known"], coverage, thin), evidence_count=sen["n_known"]))
    return out


def build_recommendations(stats: dict) -> Recommendation:
    s = stats["salary"]
    if s["n_used"] >= MIN_SALARY_N:
        band = (f"{money(s['p25'], s['currency'])} to {money(s['p75'], s['currency'])} per year "
                f"(median {money(s['median'], s['currency'])})")
    else:   # never invent a band
        band = f"Pay unknown: only {s['n_used']} postings disclose usable salaries, not enough to suggest a band."
    return Recommendation(suggested_title=stats["suggested_title"], salary_band=band,
                          top_skills=[x["skill"] for x in stats["skills"]["top"][:6]])


# ---------- keeping the LLM's words honest ----------

_NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".") for m in _NUMBER.findall(text)}


def facts_text(insights: list[Insight], stats: dict, role: str, location: str) -> str:
    o = stats["outlook"]
    lines = [f"- Role: {role}. Location: {location}."] + [f"- {i.statement}" for i in insights]
    lines.append(f"- Hiring outlook: {o['label']}. Signals: {'; '.join(o['reasons'])}.")
    return "\n".join(lines)


def check_grounded(text: str, facts: str) -> None:
    """Raise if the text contains a number that is not in the facts. Used as the LLM output validator."""
    bad = _numbers(text) - _numbers(facts)
    if bad:
        raise ValueError(f"numbers not found in the facts: {sorted(bad)}")


def fallback_narrative(stats: dict, role: str, location: str) -> Narrative:
    """Pure-Python text, used when the LLM fails validation twice on two models."""
    s, k = stats["salary"], stats["skills"]
    parts = [f"We analysed {stats['demand']['n_relevant']} relevant {role} postings in {location}."]
    if s["median"] is not None:
        parts.append(f"The median advertised pay is {money(s['median'], s['currency'])} per year.")
    else:
        parts.append("Pay could not be estimated because too few postings disclose a salary.")
    if k["top"]:
        parts.append("The most requested skills are " + ", ".join(x["skill"] for x in k["top"][:3]) + ".")
    reason = "; ".join(stats["outlook"]["reasons"])
    return Narrative(summary=" ".join(parts), outlook_reason=reason[0].upper() + reason[1:] + ".")


def build_run_notes(state: dict, stats: dict, extra_notes: list[str]) -> RunNotes:
    questions, answers = [], []
    for pair in state.get("clarifying_answers", []):
        q, _, a = pair.partition(" -> ")
        questions.append(q)
        answers.append(a)
    all_notes = state.get("run_notes", []) + extra_notes
    assumptions = [n.removeprefix("Assumption: ") for n in all_notes
                   if n.startswith("Assumption: ") or n.startswith("Request still vague")]
    return RunNotes(
        questions_asked=questions, answers_given=answers,
        postings_fetched=stats["demand"]["n_fetched"], postings_analysed=stats["demand"]["n_analysed"],
        relevant_postings=stats["demand"]["n_relevant"], retries_used=state.get("retry_count", 0),
        assumptions=assumptions + stats["assumptions"],
        llm_retries=[n for n in all_notes if "LLM " in n],   # notes written by invoke_structured start with "LLM "
        failures=state.get("errors", []),
    )