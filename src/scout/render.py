"""MarketBrief -> Markdown. The JSON and the Markdown come from the SAME object, so they cannot disagree."""
from .schemas import MarketBrief


def render_markdown(brief: MarketBrief) -> str:
    r, o, n = brief.recommendations, brief.hiring_outlook, brief.run_notes
    lines = [
        f"# Market brief: {brief.role}, {brief.location}", "",
        f"**Hiring outlook: {o.label}** - {o.reason}", "",
        "## Summary", brief.summary, "",
        "## Insights",
    ]
    lines += [f"- **{i.confidence}** (based on {i.evidence_count} postings) - {i.statement}" for i in brief.insights]
    lines += [
        "", "## Recommendations",
        f"- **Suggested job title:** {r.suggested_title}",
        f"- **Salary band:** {r.salary_band}",
        f"- **Lead the job description with:** {', '.join(r.top_skills) or 'not enough skill data'}",
        "", "## Run notes",
        f"- Postings fetched: {n.postings_fetched}; analysed: {n.postings_analysed}; relevant: {n.relevant_postings}",
        f"- Broadening retries used: {n.retries_used}",
    ]
    lines += [f"- Asked: {q} | Answered: {a}" for q, a in zip(n.questions_asked, n.answers_given)]
    lines += [f"- Assumption: {a}" for a in n.assumptions]
    lines += [f"- LLM retry: {x}" for x in n.llm_retries]
    lines += [f"- Failure: {x}" for x in n.failures]
    return "\n".join(lines)