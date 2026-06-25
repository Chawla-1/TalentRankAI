"""
Stage 1 of the pipeline — applies three sequential hard filters to go from 100K candidates
down to roughly 12–25K who are available, basically fit the JD, and aren't flagged as honeypots.
"""

import json
import os
from datetime import date, datetime

# ── Configuration ──────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Filter 1: Availability
MAX_INACTIVE_DAYS   = 90    # last_active_date must be within this many days
MIN_RESPONSE_RATE   = 0.10  # minimum recruiter_response_rate
REQUIRE_OPEN_TO_WORK = False  # if True, must have open_to_work_flag=True
                               # False = allow candidates active within 90 days even if not flagged

# Filter 2: Basic Fit
MIN_YOE = 3      # minimum years_of_experience (JD says 5-9 but we widen for safety)
MAX_YOE = 12     # maximum years_of_experience
MAX_NOTICE_DAYS = 90  # notice_period_days <= this value

# Preferred countries (India primary, others if willing to relocate)
PREFERRED_COUNTRIES = {"India"}
ACCEPT_WITH_RELOCATION = {"USA", "UK", "Canada", "Australia", "Germany", "Singapore", "UAE"}

# Tier-1 cities from JD
PREFERRED_CITY_KEYWORDS = {
    "noida", "pune", "hyderabad", "mumbai", "delhi", "gurgaon",
    "bangalore", "bengaluru", "chennai", "kolkata", "ahmedabad",
}

# Filter 3: Honeypot
HONEYPOT_THRESHOLD = 35.0   # risk_score >= this → excluded
                             # (top ~500 honeypots from honeypot_risk.py have score 26-53)

TODAY = date.today()


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def days_since(date_str: str) -> int:
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return (TODAY - d).days
    except Exception:
        return 999


def location_in_preferred_city(location: str) -> bool:
    loc_lower = location.lower()
    return any(city in loc_lower for city in PREFERRED_CITY_KEYWORDS)


# ══════════════════════════════════════════════════════════════════════════════
# FILTER 1: AVAILABILITY
# ══════════════════════════════════════════════════════════════════════════════

def filter_availability(candidates: list[dict], config: dict = None) -> tuple[list[dict], dict]:
    """Removes candidates who are clearly unavailable — inactive too long, unresponsive, or not open to work."""
    cfg = config or {}
    max_inactive  = cfg.get("max_inactive_days",    MAX_INACTIVE_DAYS)
    min_rr        = cfg.get("min_response_rate",    MIN_RESPONSE_RATE)
    require_otw   = cfg.get("require_open_to_work", REQUIRE_OPEN_TO_WORK)

    survivors = []
    reasons = {"inactive": 0, "low_response_rate": 0, "not_open_to_work": 0, "passed": 0}

    for c in candidates:
        sig = c["redrob_signals"]

        # Check open to work (optional gate)
        if require_otw and not sig.get("open_to_work_flag", False):
            reasons["not_open_to_work"] += 1
            continue

        # Check last active date
        inactive_days = days_since(sig.get("last_active_date", "2020-01-01"))
        if inactive_days > max_inactive:
            reasons["inactive"] += 1
            continue

        # Check recruiter response rate
        rr = sig.get("recruiter_response_rate", 0.0)
        if rr < min_rr:
            reasons["low_response_rate"] += 1
            continue

        survivors.append(c)
        reasons["passed"] += 1

    stats = {
        "filter": "availability",
        "input":  len(candidates),
        "output": len(survivors),
        "removed": len(candidates) - len(survivors),
        "breakdown": reasons,
        "config": {"max_inactive_days": max_inactive, "min_response_rate": min_rr,
                   "require_open_to_work": require_otw},
    }
    return survivors, stats


# ══════════════════════════════════════════════════════════════════════════════
# FILTER 2: BASIC FIT
# ══════════════════════════════════════════════════════════════════════════════

def filter_basic_fit(candidates: list[dict], config: dict = None) -> tuple[list[dict], dict]:
    """Removes candidates with fundamental mismatches on experience, notice period, or location."""
    cfg = config or {}
    min_yoe        = cfg.get("min_yoe",         MIN_YOE)
    max_yoe        = cfg.get("max_yoe",         MAX_YOE)
    max_notice     = cfg.get("max_notice_days", MAX_NOTICE_DAYS)

    survivors = []
    reasons = {
        "yoe_too_low":      0,
        "yoe_too_high":     0,
        "notice_too_long":  0,
        "wrong_location":   0,
        "passed":           0,
    }

    for c in candidates:
        p   = c["profile"]
        sig = c["redrob_signals"]
        yoe     = p.get("years_of_experience", 0)
        country = p.get("country", "")
        loc     = p.get("location", "")
        reloc   = sig.get("willing_to_relocate", False)
        notice  = sig.get("notice_period_days", 999)

        # YoE gate
        if yoe < min_yoe:
            reasons["yoe_too_low"] += 1
            continue
        if yoe > max_yoe:
            reasons["yoe_too_high"] += 1
            continue

        # Notice period gate
        if notice > max_notice:
            reasons["notice_too_long"] += 1
            continue

        # Location gate
        # Pass if: India, OR willing to relocate, OR in accepted country + willing to relocate
        in_india         = (country == "India")
        in_pref_city     = location_in_preferred_city(loc)
        in_accept_abroad = (country in ACCEPT_WITH_RELOCATION)

        location_ok = (
            in_india                           # anywhere in India
            or (in_accept_abroad and reloc)    # abroad but willing to relocate
        )

        if not location_ok:
            reasons["wrong_location"] += 1
            continue

        survivors.append(c)
        reasons["passed"] += 1

    stats = {
        "filter":  "basic_fit",
        "input":   len(candidates),
        "output":  len(survivors),
        "removed": len(candidates) - len(survivors),
        "breakdown": reasons,
        "config": {"min_yoe": min_yoe, "max_yoe": max_yoe, "max_notice_days": max_notice},
    }
    return survivors, stats


# ══════════════════════════════════════════════════════════════════════════════
# FILTER 3: HONEYPOT PRE-FILTER
# ══════════════════════════════════════════════════════════════════════════════

def load_honeypot_ids(
    honeypot_path: str = None,
    threshold: float = HONEYPOT_THRESHOLD
) -> set[str]:
    """Loads honeypot candidate IDs from honeypot_candidates.jsonl above the given risk threshold."""
    if honeypot_path is None:
        honeypot_path = os.path.join(_HERE, "honeypot_candidates.jsonl")

    if not os.path.exists(honeypot_path):
        print(f"  [WARNING] Honeypot file not found: {honeypot_path}")
        return set()

    honeypot_ids = set()
    with open(honeypot_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("risk_score", 0) >= threshold:
                honeypot_ids.add(record["candidate_id"])

    return honeypot_ids


def filter_honeypots(
    candidates: list[dict],
    honeypot_ids: set[str] = None,
    honeypot_path: str = None,
    threshold: float = HONEYPOT_THRESHOLD,
) -> tuple[list[dict], dict]:
    """Removes candidates flagged as honeypots — accepts either a pre-loaded ID set or a path to load from."""
    if honeypot_ids is None:
        honeypot_ids = load_honeypot_ids(honeypot_path, threshold)

    survivors = []
    removed   = 0

    for c in candidates:
        if c["candidate_id"] in honeypot_ids:
            removed += 1
        else:
            survivors.append(c)

    stats = {
        "filter":          "honeypot",
        "input":           len(candidates),
        "output":          len(survivors),
        "removed":         removed,
        "honeypot_ids_loaded": len(honeypot_ids),
        "threshold":       threshold,
    }
    return survivors, stats


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED: APPLY ALL THREE FILTERS IN SEQUENCE
# ══════════════════════════════════════════════════════════════════════════════

def apply_all_filters(
    candidates: list[dict],
    honeypot_ids: set[str] = None,
    config: dict = None,
    verbose: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Runs all three Stage 1 filters in sequence and returns the survivors plus per-filter stats."""
    cfg = config or {}
    all_stats = []

    if verbose:
        print(f"\n{'='*55}")
        print(f"  STAGE 1: HARD FILTERING  (input: {len(candidates):,})")
        print(f"{'='*55}")

    # Filter 1: Availability
    survivors, stats1 = filter_availability(candidates, cfg.get("availability"))
    all_stats.append(stats1)
    if verbose:
        _print_filter_stats(stats1)

    # Filter 2: Basic Fit
    survivors, stats2 = filter_basic_fit(survivors, cfg.get("basic_fit"))
    all_stats.append(stats2)
    if verbose:
        _print_filter_stats(stats2)

    # Filter 3: Honeypot
    survivors, stats3 = filter_honeypots(survivors, honeypot_ids)
    all_stats.append(stats3)
    if verbose:
        _print_filter_stats(stats3)

    if verbose:
        reduction = (1 - len(survivors) / len(candidates)) * 100
        print(f"\n  Final: {len(candidates):,} → {len(survivors):,} "
              f"(removed {len(candidates)-len(survivors):,} = {reduction:.1f}%)")
        print(f"{'='*55}\n")

    return survivors, all_stats


def _print_filter_stats(stats: dict) -> None:
    name    = stats["filter"].upper()
    removed = stats["removed"]
    output  = stats["output"]
    pct     = removed / max(stats["input"], 1) * 100
    print(f"\n  [{name}]  removed {removed:>6,} ({pct:.1f}%)  →  {output:,} remain")
    if "breakdown" in stats:
        for reason, count in stats["breakdown"].items():
            if count > 0 and reason != "passed":
                print(f"    • {reason:<25} {count:>7,}")
