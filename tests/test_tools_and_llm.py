"""Tool-level failure handling (fake HTTP) and the LLM retry/fallback wrapper (fake models)."""
import httpx
import pytest
from tenacity import wait_none

from scout import llm, tools
from scout.brief import check_grounded
from scout.schemas import Narrative
from scout.tools import dedupe_postings

JOB = {"id": 1, "title": "Data <strong>Analyst</strong>", "company": {"display_name": "Acme"},
       "location": {"display_name": "Pune"}, "created": "2026-12-10T00:00:00Z", "description": "SQL"}


def _resp(status, body=None):
    # the URL contains a fake key so we can prove it never leaks into error messages
    return httpx.Response(status, json=body or {}, request=httpx.Request("GET", "https://api.adzuna.com/x?app_key=SECRET"))


@pytest.fixture
def adzuna(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "SECRET")
    monkeypatch.setattr(tools._fetch_page.retry, "wait", wait_none())    # no real sleeping in tests

    def install(sequence):
        calls = []

        def fake_get(url, params=None, timeout=None):
            calls.append(url)
            item = sequence[min(len(calls) - 1, len(sequence) - 1)]
            if isinstance(item, Exception):
                raise item
            return item
        monkeypatch.setattr(tools.httpx, "get", fake_get)
        return calls
    return install


ARGS = {"what": "Data Analyst", "where": "Pune", "country": "in", "pages": 1}


def test_429_is_retried_then_reported_not_raised(adzuna):
    calls = adzuna([_resp(429)])
    r = tools.search_jobs.invoke(ARGS)
    assert len(calls) == 4                                  # 1 try + 3 retries
    assert r["ok"] is False and "failing after retries" in r["error"] and r["postings"] == []


def test_timeout_then_success(adzuna):
    calls = adzuna([httpx.ReadTimeout("slow"), _resp(200, {"results": [JOB]})])
    r = tools.search_jobs.invoke(ARGS)
    assert len(calls) == 2 and r["ok"] and r["error"] is None
    assert r["postings"][0]["title"] == "Data Analyst"       # <strong> tags stripped


def test_500_then_empty_result_is_ok_not_an_error(adzuna):
    adzuna([_resp(500), _resp(200, {"results": []})])
    r = tools.search_jobs.invoke(ARGS)
    assert r["ok"] is True and r["postings"] == [] and r["error"] is None


def test_401_is_not_retried_and_never_leaks_the_key(adzuna):
    calls = adzuna([_resp(401)])
    r = tools.search_jobs.invoke(ARGS)
    assert len(calls) == 1                                  # a bad key will not fix itself
    assert r["ok"] is False and "401" in r["error"] and "SECRET" not in r["error"]


def test_unsupported_country_makes_no_http_call(adzuna):
    calls = adzuna([_resp(200)])
    r = tools.search_jobs.invoke({**ARGS, "country": "xx"})
    assert calls == [] and r["ok"] is False


# ---- 7. duplicates ----
def test_dedupe_by_id_and_by_normalised_title_company_location():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Pune"}
    same_id = dict(a, title="Other title")
    same_text = dict(a, id="2", title="Data  Analyst!")
    different = dict(a, id="3", company="Beta")
    assert len(dedupe_postings([a, same_id, same_text, different])) == 2


# ---- 6. malformed LLM output: retry, then fallback model ----
class _Model:
    def __init__(self, script):
        self.script = list(script)

    def with_structured_output(self, schema):
        return self

    def invoke(self, prompt):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _patch(monkeypatch, script):
    used = []
    model = _Model(script)

    def fake_get_llm(temperature=0.0, fallback=False):
        used.append(fallback)
        return model
    monkeypatch.setattr(llm, "get_llm", fake_get_llm)
    return used


GOOD = Narrative(summary="Fine.", outlook_reason="Fine.")


def test_unparseable_output_retries_then_uses_fallback_model(monkeypatch):
    used = _patch(monkeypatch, [None, ValueError("bad json"), GOOD])
    result, notes = llm.invoke_structured(Narrative, "prompt")
    assert result == GOOD and len(notes) == 2
    assert used == [False, False, True]                      # primary, primary, then the fallback model


def test_all_attempts_fail_returns_none_with_four_notes(monkeypatch):
    _patch(monkeypatch, [None, None, None, None])
    result, notes = llm.invoke_structured(Narrative, "prompt")
    assert result is None and len(notes) == 4


def test_invented_number_fails_validation_and_is_retried(monkeypatch):
    _patch(monkeypatch, [Narrative(summary="Pay is 99.", outlook_reason="ok."), GOOD])
    result, notes = llm.invoke_structured(Narrative, "prompt", validate=lambda n: check_grounded(n.summary, "- 50 postings"))
    assert result == GOOD and "numbers not found" in notes[0]