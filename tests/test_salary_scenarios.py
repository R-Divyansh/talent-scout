from scout.stats import salary_summary


def test_all_hourly_postings_are_annualised():
    postings = [{"salary_min": h, "salary_max": h, "salary_is_predicted": False} for h in (20, 25, 30)]
    s = salary_summary(postings, "us")
    assert s["n_rescaled_hourly"] == 3 and s["median"] == 52_000        # 25 x 2080


def test_mixed_hourly_and_annual_end_up_in_one_period():
    postings = [{"salary_min": 25, "salary_max": 25, "salary_is_predicted": False},          # hourly
                {"salary_min": 52_000, "salary_max": 52_000, "salary_is_predicted": False}]  # annual
    s = salary_summary(postings, "us")
    assert s["n_rescaled_hourly"] == 1 and s["median"] == 52_000 and s["period"] == "annual"


def test_no_salary_gives_none_and_zero_disclosure():
    s = salary_summary([{"salary_min": None, "salary_max": None}] * 5, "us")
    assert s["median"] is None and s["disclosure_share"] == 0.0