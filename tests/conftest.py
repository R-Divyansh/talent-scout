"""Test helpers: a fake LLM layer, a fake jobs tool, and a runner that handles pauses like the CLI."""
import re
from datetime import datetime, timedelta, timezone

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout import analysis, nodes
from scout.graph import build_graph
from scout.schemas import BatchExtract, ClarityCheck, Narrative, PostingExtract, SearchPlan, SkillMerge


def make_postings(n, title="Data Analyst", salary=None, predicted=False, days_old=3):
    """n unique fake postings. salary = (min, max) or None."""
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return [{
        "id": f"id{i}", "title": title, "company": f"Company {i % 40}", "location": f"Area {i}",
        "salary_min": salary[0] if salary else None, "salary_max": salary[1] if salary else None,
        "salary_is_predicted": predicted, "created": created, "contract_time": "full_time",
        "description": "Work with SQL and Excel.", "url": f"https://example.com/{i}",
    } for i in range(n)]


class FakeLLM:
    """Stands in for invoke_structured. Answers by schema. `fail` = schemas that always fail."""

    def __init__(self, clear=True, fail=(), role="Data Analyst", location="Bangalore"):
        self.clear, self.fail, self.role, self.location = clear, tuple(fail), role, location

    def __call__(self, schema, prompt, validate=None, attempts_per_model=2):
        if schema in self.fail:
            return None, [f"LLM primary model, attempt 1 failed (simulated {schema.__name__})"]
        if schema is ClarityCheck:
            return ClarityCheck(
                is_clear=self.clear, reasoning="fake", role=self.role, location=self.location,
                seniority="", remote="", currency="",
                questions=[] if self.clear else ["Which kind of engineer?"],
                assumptions=[] if self.clear else ["Assumed software engineering across the whole country."],
            ), []
        if schema is SearchPlan:
            return SearchPlan(country="in", where="Bangalore", title_variants=["Data Analyst", "Business Data Analyst"],
                              max_days_old=30, target_postings=100, rationale="test plan"), []
        if schema is BatchExtract:
            refs = re.findall(r"\[(P\d+)\]", prompt)
            return BatchExtract(items=[PostingExtract(ref=r, is_relevant=True, skills=["Postgres", "SQL", "Excel"],
                                                      seniority="mid") for r in refs]), []
        if schema is SkillMerge:
            return SkillMerge(groups=[]), []
        if schema is Narrative:
            result = Narrative(summary="The market looks active.", outlook_reason="The signals support this label.")
            if validate:
                validate(result)
            return result, []
        raise AssertionError(f"unexpected schema {schema}")


class FakeSearchTool:
    """Stands in for the search_jobs @tool inside fetch_postings."""

    def __init__(self, postings, error=None):
        self.postings, self.error, self.calls = postings, error, []

    def invoke(self, args):
        self.calls.append(args)
        return {"ok": self.error is None, "postings": list(self.postings), "error": self.error}


class _NoToolCalls:
    tool_calls: list = []


class _FakeChat:
    """Stands in for get_llm() inside fetch_postings: makes no tool calls, so the plan's defaults are used."""
    def bind_tools(self, tools):
        return self

    def invoke(self, prompt):
        return _NoToolCalls()


@pytest.fixture
def install(monkeypatch):
    def _install(fake_llm, postings, search_error=None):
        tool = FakeSearchTool(postings, search_error)
        monkeypatch.setattr(nodes, "invoke_structured", fake_llm)
        monkeypatch.setattr(analysis, "invoke_structured", fake_llm)
        monkeypatch.setattr(nodes, "get_llm", lambda *a, **k: _FakeChat())
        monkeypatch.setattr(nodes, "search_jobs", tool)
        return tool
    return _install


def run_graph(request, answers=(), **extra):
    """Run the real graph. Each pause consumes the next item of `answers` as the resume value (like the CLI)."""
    graph = build_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    config = {"configurable": {"thread_id": "t1"}, "max_concurrency": 4}
    graph_input = {"request": request, "user_id": "test", "require_plan_approval": False, **extra}
    answers, pauses = iter(answers), []
    while True:
        graph.invoke(graph_input, config)
        snap = graph.get_state(config)
        interrupts = snap.tasks[0].interrupts if snap.tasks else ()
        if not interrupts:
            return snap.values, pauses
        pauses.append(interrupts[0].value)
        graph_input = Command(resume=next(answers))