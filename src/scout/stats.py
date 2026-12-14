"""All numbers in the brief are computed here. No LLM, no network: easy to test and to trust."""
import re
from collections import Counter
from datetime import datetime, timezone

# ---------------- currency and salary normalisation ----------------

CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "nz": "NZD", "sg": "SGD",
    "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    **{c: "EUR" for c in ("at", "be", "de", "es", "fr", "it", "nl")},
}

PERIODS_PER_YEAR = {"hourly": 2080, "daily": 260, "weekly": 52, "monthly": 12, "annual": 1}  # 2080 = 40h x 52w

# Below this, a number is implausible as a yearly salary, so we treat it as hourly.
ANNUAL_FLOOR = {"in": 5_000}
DEFAULT_ANNUAL_FLOOR = 1_000

MIN_N_FOR_OUTLIERS = 8   # IQR needs enough points to mean anything


def to_annual(amount: float, period: str) -> float:
    """Convert a pay amount in any period to a yearly amount."""
    return amount * PERIODS_PER_YEAR[period]


def guess_period(amount: float, country: str) -> str:
    """Adzuna normally gives annual figures. Only a value far too small for a year is treated as hourly.
    Monthly and daily figures are NOT auto-detected: they overlap with low annual pay, so guessing would be unsafe."""
    floor = ANNUAL_FLOOR.get(country, DEFAULT_ANNUAL_FLOOR)
    return "hourly" if amount < floor else "annual"


def _has_salary(p: dict) -> bool:
    return any(isinstance(p.get(k), (int, float)) and p[k] > 0 for k in ("salary_min", "salary_max"))


def posting_salary(p: dict, country: str) -> tuple[float, bool]:
    """Return (annual salary, was_rescaled). Uses the midpoint of min and max."""
    vals = [p[k] for k in ("salary_min", "salary_max") if isinstance(p.get(k), (int, float)) and p[k] > 0]
    amount = sum(vals) / len(vals)
    period = guess_period(amount, country)
    return to_annual(amount, period), period != "annual"


def percentile(values: list[float], p: float) -> float | None:
    """Percentile with linear interpolation (the same method as numpy's default)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def drop_outliers(values: list[float], min_n: int = MIN_N_FOR_OUTLIERS) -> tuple[list[float], int]:
    """Tukey's IQR rule: drop values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. Skipped for tiny samples."""
    if len(values) < min_n:
        return list(values), 0
    q1, q3 = percentile(values, 25), percentile(values, 75)
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [v for v in values if low <= v <= high]
    return kept, len(values) - len(kept)


def salary_summary(relevant: list[dict], country: str) -> dict:
    """Pay statistics from relevant postings. Predicted (Adzuna-estimated) salaries are excluded."""
    disclosed = [p for p in relevant if _has_salary(p) and not p.get("salary_is_predicted")]
    predicted = [p for p in relevant if _has_salary(p) and p.get("salary_is_predicted")]
    values, rescaled = [], 0
    for p in disclosed:
        value, was_rescaled = posting_salary(p, country)
        values.append(value)
        rescaled += was_rescaled
    kept, dropped = drop_outliers(values)
    n_rel = len(relevant)
    return {
        "currency": CURRENCY_BY_COUNTRY.get(country, ""),
        "period": "annual",
        "n_relevant": n_rel,
        "n_disclosed": len(disclosed),
        "n_predicted_excluded": len(predicted),
        "disclosure_share": len(disclosed) / n_rel if n_rel else 0.0,
        "n_used": len(kept),
        "n_outliers_dropped": dropped,
        "n_rescaled_hourly": rescaled,
        "median": percentile(kept, 50),
        "p25": percentile(kept, 25),
        "p75": percentile(kept, 75),
    }


# ---------------- skills ----------------

_CANONICAL_SKILLS = {   # canonical name -> spelling variants. Extend this as you see leftovers in real runs.
    "PostgreSQL": ["postgres", "postgresql", "psql", "postgre sql"],
    "MySQL": ["mysql", "my sql"],
    "SQL": ["sql", "t-sql", "tsql", "structured query language"],
    "JavaScript": ["js", "javascript", "java script", "ecmascript"],
    "TypeScript": ["ts", "typescript"],
    "Python": ["python", "python3", "python 3"],
    "R": ["r", "r programming", "r language"],
    "Kubernetes": ["k8s", "kubernetes"],
    "Microsoft Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi", "microsoft power bi", "ms power bi"],
    "Tableau": ["tableau"],
    "Amazon Web Services": ["aws", "amazon web services"],
    "Google Cloud Platform": ["gcp", "google cloud", "google cloud platform"],
    "Microsoft Azure": ["azure", "microsoft azure"],
    "Machine Learning": ["ml", "machine learning"],
    "Node.js": ["node", "nodejs", "node.js"],
    "React": ["react", "reactjs", "react.js"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
}
ALIASES = {variant: canon for canon, variants in _CANONICAL_SKILLS.items() for variant in variants + [canon.lower()]}


def skill_key(raw: str) -> str:
    """Lowercase, keep letters, digits and + # . - only, collapse spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9+#.\- ]", "", raw.lower())).strip()


def canonical_name(raw: str, merge_map: dict | None = None) -> str:
    """Alias map first, then the LLM merge map, else the raw spelling."""
    key = skill_key(raw)
    if key in ALIASES:
        return ALIASES[key]
    if merge_map and key in merge_map:
        return merge_map[key]
    return raw.strip()


def leftover_skill_counts(skill_lists: list[list[str]], min_postings: int = 2) -> Counter:
    """Skills the alias map does not know, counted once per posting. These go to the LLM merge step."""
    counts: Counter = Counter()
    for skills in skill_lists:
        for key in {skill_key(s) for s in skills}:
            if key and key not in ALIASES:
                counts[key] += 1
    return Counter({k: v for k, v in counts.items() if v >= min_postings})


def count_skills(skill_lists: list[list[str]], merge_map: dict | None = None, top_n: int = 10) -> list[dict]:
    """Count each skill ONCE PER POSTING. `share` = postings with the skill / postings that list any skill."""
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for skills in skill_lists:
        names: dict[str, str] = {}                 # a dict keyed by lowercase name: a posting counts a skill once
        for raw in skills:
            if skill_key(raw):
                name = canonical_name(raw, merge_map)
                names.setdefault(name.lower(), name)
        for key, name in names.items():
            counts[key] += 1
            display.setdefault(key, name)
    total = len(skill_lists)
    return [{"skill": display[k], "count": c, "share": c / total} for k, c in counts.most_common(top_n)]


# ---------------- demand ----------------

def _age_days(created: str | None, now: datetime) -> int | None:
    try:
        return (now - datetime.fromisoformat(created.replace("Z", "+00:00"))).days
    except (AttributeError, ValueError):
        return None


def demand_summary(relevant: list[dict], now: datetime | None = None) -> dict:
    """Recency shares and top employers."""
    now = now or datetime.now(timezone.utc)
    ages = [a for a in (_age_days(p.get("created"), now) for p in relevant) if a is not None]

    def share(days: int) -> float | None:
        return sum(1 for a in ages if a <= days) / len(ages) if ages else None

    employers: Counter = Counter()
    display: dict[str, str] = {}
    for p in relevant:
        name = (p.get("company") or "").strip()
        if name:
            employers[name.lower()] += 1
            display.setdefault(name.lower(), name)
    return {
        "recent7": share(7), "recent14": share(14), "recent30": share(30),
        "top_employers": [[display[k], c] for k, c in employers.most_common(5)],
        "n_employers": len(employers),
    }


def seniority_summary(labels: list[str]) -> dict:
    known = [x for x in labels if x != "unknown"]
    senior = sum(1 for x in known if x in ("senior", "lead"))
    return {"n_known": len(known), "senior_share": senior / len(known) if known else 0.0}


def most_common_title(relevant: list[dict], fallback: str) -> str:
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for p in relevant:
        title = (p.get("title") or "").strip()
        if title and len(title.split()) <= 6:      # long titles are usually noisy ("... - Mumbai - Urgent")
            counts[title.lower()] += 1
            display.setdefault(title.lower(), title)
    return display[counts.most_common(1)[0][0]] if counts else fallback


# ---------------- confidence tags ----------------
# n        = postings the number was computed from (sample size)
# coverage = share of the market sample that number could use (e.g. share of postings that disclose pay)
HIGH_MIN_N, HIGH_MIN_COVERAGE = 30, 0.50
MEDIUM_MIN_N, MEDIUM_MIN_COVERAGE = 10, 0.25


def confidence_level(n: int, coverage: float = 1.0, thin_market: bool = False) -> str:
    if thin_market:                                   # honesty rule: too few postings overall -> always Low
        return "Low"
    if n >= HIGH_MIN_N and coverage >= HIGH_MIN_COVERAGE:
        return "High"
    if n >= MEDIUM_MIN_N and coverage >= MEDIUM_MIN_COVERAGE:
        return "Medium"
    return "Low"


# ---------------- hiring outlook rubric ----------------

def hiring_outlook(n_relevant: int, n_employers: int, recent14: float | None, senior_share: float,
                   n_seniority_known: int, salary_spread: float, n_salary: int, thin: bool) -> tuple[str, list[str]]:
    """Transparent points rubric (0-6). Returns (label, reasons). The LLM only phrases the reason later.

    It is a DEMAND-SIDE proxy: Adzuna tells us nothing about how many candidates exist.
    """
    if thin:
        return "Competitive", [f"only {n_relevant} relevant postings were found, too few to judge, so the middle category is used"]
    score, reasons = 0, []
    if n_relevant >= 100:
        score += 2
        reasons.append(f"high posting volume ({n_relevant} relevant postings)")
    elif n_relevant >= 30:
        score += 1
        reasons.append(f"moderate posting volume ({n_relevant} relevant postings)")
    if n_employers >= 30:
        score += 1
        reasons.append(f"{n_employers} different employers are hiring")
    if recent14 is not None and recent14 >= 0.6:
        score += 1
        reasons.append(f"{recent14:.0%} of postings are from the last 14 days")
    if n_seniority_known >= 10 and senior_share >= 0.5:
        score += 1
        reasons.append(f"{senior_share:.0%} of postings ask for senior or lead experience")
    if n_salary >= 10 and salary_spread >= 0.5:
        score += 1
        reasons.append(f"pay is spread widely (the middle 50% spans {salary_spread:.0%} of the median)")
    label = "Hard to fill" if score >= 4 else "Competitive" if score >= 2 else "Favourable"
    return label, reasons or ["low volume, few employers and no pressure signals"]