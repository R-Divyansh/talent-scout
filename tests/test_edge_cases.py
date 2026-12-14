"""Edge-case scenarios from the assessment, run through the REAL graph with a fake LLM and a fake jobs API."""
from scout.schemas import BatchExtract, ClarityCheck, Narrative, SearchPlan

from .conftest import FakeLLM, make_postings, run_graph


# ---- 1. more than 200 postings ----
def test_500_postings_are_batched_and_merged(install):
    tool = install(FakeLLM(), make_postings(500))
    final, pauses = run_graph("Data Analyst, Bangalore")
    assert pauses == []                                   # a clear request never pauses
    assert len(final["postings"]) == 500                  # 2 title variants returned the same 500: deduped
    assert len(tool.calls) == 2
    assert len(final["batches"]) == 16                    # cost cap 400 postings / 25 per batch
    assert all(len(b) <= 25 for b in final["batches"])
    ids = [r["id"] for r in final["batch_results"]]
    assert len(ids) == 400 and len(set(ids)) == 400       # every worker's rows merged, none lost or doubled
    assert final["brief"]["run_notes"]["postings_analysed"] == 400
    assert any("Cost cap" in n for n in final["run_notes"])


# ---- 2. niche role / tiny location ----
def test_niche_role_broadens_twice_then_continues_and_says_so(install):
    install(FakeLLM(), make_postings(3))
    final, _ = run_graph("Data Analyst, Tinyville")
    brief = final["brief"]
    assert final["retry_count"] == 2                      # never a third retry
    assert brief["run_notes"]["retries_used"] == 2
    assert "Evidence is thin" in brief["summary"]
    assert {i["confidence"] for i in brief["insights"]} == {"Low"}      # honesty rule
    assert brief["hiring_outlook"]["label"] == "Competitive"           # not "Favourable" from tiny volume


def test_zero_postings_and_api_failure_do_not_crash(install):
    install(FakeLLM(), [], search_error="Adzuna still failing after retries on page 1: HTTP 429")
    final, _ = run_graph("Data Analyst, Tinyville")
    brief = final["brief"]
    assert brief["run_notes"]["postings_analysed"] == 0
    assert brief["run_notes"]["failures"]                                # the API error is reported, not hidden
    assert brief["recommendations"]["salary_band"].startswith("Pay unknown")


# ---- 3. vague request + vague answers ----
def test_vague_request_and_vague_answers_stay_bounded(install):
    install(FakeLLM(clear=False, role="Engineer", location=""), make_postings(30, title="Engineer"))
    final, pauses = run_graph("engineer", answers=[["anything"], ["whatever"]])
    assert len(pauses) == 2 and pauses[0]["kind"] == "questions"       # two pauses, then the cap
    assert final["clarify_rounds"] == 2
    assert any("still vague" in n for n in final["run_notes"])
    brief = final["brief"]
    assert brief["run_notes"]["answers_given"] == ["anything", "whatever"]
    assert any("software engineering" in a for a in brief["run_notes"]["assumptions"])


# ---- second pause: cancel, edit, bad edit ----
def test_cancel_at_plan_approval_ends_without_a_brief(install):
    install(FakeLLM(), make_postings(30))
    final, pauses = run_graph("Data Analyst, Bangalore", answers=[{"approved": False, "edits": {}}],
                              require_plan_approval=True)
    assert pauses[0]["kind"] == "plan"
    assert final["plan_approved"] is False and "brief" not in final


def test_valid_plan_edit_is_applied(install):
    install(FakeLLM(), make_postings(30))
    final, _ = run_graph("Data Analyst, Bangalore", answers=[{"approved": True, "edits": {"max_days_old": "7"}}],
                         require_plan_approval=True)
    assert final["search_plan"]["max_days_old"] == 7


def test_invalid_plan_edit_is_rejected_and_original_kept(install):
    install(FakeLLM(), make_postings(30))
    final, _ = run_graph("Data Analyst, Bangalore", answers=[{"approved": True, "edits": {"max_days_old": "abc"}}],
                         require_plan_approval=True)
    assert final["search_plan"]["max_days_old"] == 30
    assert any("rejected" in n for n in final["run_notes"])


# ---- 4. salary: none at all ----
def test_no_salary_data_says_pay_unknown_and_never_invents_a_band(install):
    install(FakeLLM(), make_postings(40, salary=None))
    brief = run_graph("Data Analyst, Bangalore")[0]["brief"]
    assert brief["recommendations"]["salary_band"].startswith("Pay unknown")
    assert not any("Median advertised pay" in i["statement"] for i in brief["insights"])


def test_predicted_only_salaries_count_as_undisclosed(install):
    install(FakeLLM(), make_postings(40, salary=(600_000, 800_000), predicted=True))
    brief = run_graph("Data Analyst, Bangalore")[0]["brief"]
    assert brief["recommendations"]["salary_band"].startswith("Pay unknown")
    assert any("estimated salary" in i["statement"] for i in brief["insights"])


# ---- 6. malformed LLM output, seen from the graph ----
def test_all_batches_failing_degrades_to_title_matching(install):
    install(FakeLLM(fail=(BatchExtract,)), make_postings(30))
    final, _ = run_graph("Data Analyst, Bangalore")
    assert final["batch_results"] == []
    assert any("LLM extraction failed" in e for e in final["errors"])
    brief = final["brief"]
    assert brief["run_notes"]["relevant_postings"] == 30              # counted by title instead
    assert brief["recommendations"]["top_skills"] == []               # no skill data, and no made-up skills


def test_narrative_failure_falls_back_to_python_template(install):
    install(FakeLLM(fail=(Narrative,)), make_postings(40))
    brief = run_graph("Data Analyst, Bangalore")[0]["brief"]
    assert brief["summary"].startswith("We analysed")
    assert any("Python template" in n for n in brief["run_notes"]["llm_retries"])


def test_phase1_nodes_fall_back_when_the_llm_is_down(install):
    install(FakeLLM(fail=(ClarityCheck, SearchPlan)), make_postings(3))
    final, _ = run_graph("Data Analyst, Bangalore")
    assert final["role"] == "Data Analyst" and final["location"] == "Bangalore"   # parsed by comma
    assert final["retry_count"] == 2
    assert final["search_plan"]["max_days_old"] == 90 and final["search_plan"]["where"] == ""   # fixed-rule widening
    assert "brief" in final