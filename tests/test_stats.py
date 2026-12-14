from scout.stats import (confidence_level, count_skills, drop_outliers, hiring_outlook,
                         percentile, salary_summary, to_annual)


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([10], 25) == 10
    assert percentile([], 50) is None


def test_to_annual():
    assert to_annual(20, "hourly") == 41_600
    assert to_annual(5_000, "monthly") == 60_000


def test_outliers_dropped_only_with_enough_points():
    kept, dropped = drop_outliers([10, 10, 11, 11, 11, 12, 12, 12, 1000])
    assert dropped == 1 and 1000 not in kept
    assert drop_outliers([1, 2, 1000]) == ([1, 2, 1000], 0)   # too few points: untouched


def test_skill_counted_once_per_posting_and_variants_merged():
    lists = [["Postgres", "PostgreSQL", "SQL"], ["postgresql"], ["Excel"]]
    top = count_skills(lists)
    assert top[0]["skill"] == "PostgreSQL" and top[0]["count"] == 2
    assert abs(top[0]["share"] - 2 / 3) < 1e-9


def test_salary_excludes_predicted_and_rescales_hourly():
    postings = [
        {"salary_min": 600_000, "salary_max": 800_000, "salary_is_predicted": False},
        {"salary_min": 500_000, "salary_max": 500_000, "salary_is_predicted": True},    # estimate: excluded
        {"salary_min": None, "salary_max": None, "salary_is_predicted": False},          # no pay
        {"salary_min": 500, "salary_max": 500, "salary_is_predicted": False},            # looks hourly in India
    ]
    s = salary_summary(postings, "in")
    assert (s["n_disclosed"], s["n_predicted_excluded"], s["n_rescaled_hourly"]) == (2, 1, 1)
    assert s["disclosure_share"] == 0.5
    assert s["median"] == 870_000          # midpoint of 700,000 and 500 * 2080 = 1,040,000
    assert s["currency"] == "INR"


def test_no_salary_data_gives_none_not_a_made_up_number():
    s = salary_summary([{"salary_min": None, "salary_max": None}], "us")
    assert s["median"] is None and s["n_used"] == 0


def test_confidence_thresholds():
    assert confidence_level(40, 0.8) == "High"
    assert confidence_level(40, 0.4) == "Medium"     # many postings but under half are usable
    assert confidence_level(15, 0.3) == "Medium"
    assert confidence_level(5, 1.0) == "Low"
    assert confidence_level(100, 1.0, thin_market=True) == "Low"


def test_outlook_is_middle_category_when_evidence_is_thin():
    label, _ = hiring_outlook(3, 2, None, 0.0, 0, 0.0, 0, thin=True)
    assert label == "Competitive"