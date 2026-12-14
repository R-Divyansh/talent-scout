from scout.nodes import route_after_approval, route_after_check, route_after_clarity_check


def test_clear_request_skips_clarify():
    assert route_after_clarity_check({"is_clear": True, "clarify_rounds": 0}) == "plan_search"


def test_unclear_request_asks_until_round_cap():
    assert route_after_clarity_check({"is_clear": False, "clarify_rounds": 1}) == "clarify"
    assert route_after_clarity_check({"is_clear": False, "clarify_rounds": 2}) == "plan_search"   # cap: proceed


def test_broaden_at_most_twice():
    assert route_after_check({"enough_postings": False, "retry_count": 1}) == "broaden_search"
    assert route_after_check({"enough_postings": False, "retry_count": 2}) == "prepare_batches"
    assert route_after_check({"enough_postings": True, "retry_count": 0}) == "prepare_batches"


def test_cancelled_plan_ends_the_run():
    assert route_after_approval({"plan_approved": False}) == "end"
    assert route_after_approval({"plan_approved": True}) == "fetch_postings"