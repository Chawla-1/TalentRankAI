"""
Stage 4 of the pipeline — blends the rule-based score (60%) and semantic similarity (40%),
applies recency/response/open-source boosts on the top 150, runs a final honeypot check,
enforces company diversity, and delivers the final top-100 ranked list.
"""

import json
import os
from datetime import date, datetime

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TODAY = date.today()

# Blend weights per roadmap
RULE_WEIGHT     = 0.6
SEMANTIC_WEIGHT = 0.4

# Boost values
RECENCY_BOOST      = 5.0   # active within 30 days
RESPONSE_BOOST     = 5.0   # rr > 0.8 and response_time < 24h
OPEN_SOURCE_BOOST  = 5.0   # github > 50


def _days_since(date_str: str) -> int:
    try:
        return (TODAY - datetime.strptime(date_str, "%Y-%m-%d").date()).days
    except Exception:
        return 999


def _normalize(values: list[float]) -> list[float]:
    """Min-max normalize a list to 0-100."""
    if not values:
        return values
    lo, hi = min(values), max(values)
    if hi == lo:
        return [50.0] * len(values)
    return [(v - lo) / (hi - lo) * 100 for v in values]


def blend_and_rank(
    rule_scores:       list[dict],
    semantic_results:  list[dict],
    candidates:        list[dict],
    honeypot_ids:      set[str] = None,
    rule_weight:       float = RULE_WEIGHT,
    semantic_weight:   float = SEMANTIC_WEIGHT,
    top_n:             int = 100,
    verbose:           bool = True,
) -> list[dict]:
    """Combines rule-based and semantic scores, applies boosts and diversity checks, and returns the final top-N."""
    honeypot_ids = honeypot_ids or set()

    # ── Build lookup maps ────────────────────────────────────────────────────
    rule_map     = {r["candidate_id"]: r for r in rule_scores}
    semantic_map = {s["candidate_id"]: s["semantic_score"] for s in semantic_results}
    cand_map     = {c["candidate_id"]: c for c in candidates}

    # ── Candidate pool: union of both sets ───────────────────────────────────
    # Everyone who passed Stage 2 OR scored in Stage 3 top-2000
    all_cids = set(rule_map.keys()) | set(semantic_map.keys())
    if verbose:
        print(f"Blending {len(all_cids):,} candidates "
              f"(rule={len(rule_map):,}, semantic={len(semantic_map):,})")

    # ── Collect raw scores ────────────────────────────────────────────────────
    raw_rule_scores = []
    raw_sem_scores  = []
    cid_list        = list(all_cids)

    for cid in cid_list:
        raw_rule_scores.append(rule_map[cid]["final_rule_score"] if cid in rule_map else 0.0)
        raw_sem_scores.append(semantic_map.get(cid, 0.0))

    # ── Normalise both to 0-100 ───────────────────────────────────────────────
    # Rule scores are already 0-100
    # Semantic scores are cosine similarity 0-1 → scale to 0-100
    norm_rule = raw_rule_scores                       # already 0-100
    norm_sem  = [s * 100 for s in raw_sem_scores]    # 0-1 → 0-100

    # ── Blend ─────────────────────────────────────────────────────────────────
    blended = []
    for i, cid in enumerate(cid_list):
        blend_score = rule_weight * norm_rule[i] + semantic_weight * norm_sem[i]
        blended.append({
            "candidate_id":       cid,
            "blend_score":        round(blend_score, 4),
            "rule_score":         round(norm_rule[i], 4),
            "semantic_score":     round(raw_sem_scores[i], 4),
            "rule_details":       rule_map.get(cid, {}),
        })

    # Sort by blend score descending
    blended.sort(key=lambda x: -x["blend_score"])

    # ── Apply boosts on top 150 ───────────────────────────────────────────────
    top150 = blended[:150]
    for entry in top150:
        cid  = entry["candidate_id"]
        cand = cand_map.get(cid)
        if cand is None:
            continue
        sig  = cand["redrob_signals"]
        boost_applied = []

        # 1. Recency Boost: active within 30 days
        inactive_days = _days_since(sig.get("last_active_date", "2020-01-01"))
        if inactive_days <= 30:
            entry["blend_score"] += RECENCY_BOOST
            boost_applied.append(f"recency+{RECENCY_BOOST}")

        # 2. Response Rate Boost: rr > 0.8 AND avg_response_time < 24h
        rr = sig.get("recruiter_response_rate", 0)
        rt = sig.get("avg_response_time_hours", 999)
        if rr > 0.8 and rt < 24:
            entry["blend_score"] += RESPONSE_BOOST
            boost_applied.append(f"response+{RESPONSE_BOOST}")

        # 3. Open Source Boost: github > 50
        github = sig.get("github_activity_score", -1)
        if github > 50:
            entry["blend_score"] += OPEN_SOURCE_BOOST
            boost_applied.append(f"github+{OPEN_SOURCE_BOOST}")

        entry["boosts"] = boost_applied

    # Re-sort after boosts
    top150.sort(key=lambda x: -x["blend_score"])

    # ── Honeypot Final Check ──────────────────────────────────────────────────
    before_hp = len(top150)
    top150 = [e for e in top150 if e["candidate_id"] not in honeypot_ids]
    removed_hp = before_hp - len(top150)
    if verbose and removed_hp:
        print(f"  Honeypot final check: removed {removed_hp} from top 150")

    # ── Diversity Check ───────────────────────────────────────────────────────
    # No more than 3 candidates from the same company in top 100
    company_counts: dict[str, int] = {}
    diverse_top100 = []
    skipped_for_diversity = []

    for entry in top150:
        if len(diverse_top100) >= top_n:
            break
        cid   = entry["candidate_id"]
        cand  = cand_map.get(cid)
        co    = cand["profile"]["current_company"].lower() if cand else "unknown"

        company_counts[co] = company_counts.get(co, 0) + 1
        if company_counts[co] > 3:
            skipped_for_diversity.append(cid)
            continue

        diverse_top100.append(entry)

    if verbose and skipped_for_diversity:
        print(f"  Diversity check: skipped {len(skipped_for_diversity)} "
              f"(same company limit)")

    # If diversity removed too many, fill from remainder
    if len(diverse_top100) < top_n:
        remaining = [e for e in top150
                     if e["candidate_id"] not in {x["candidate_id"] for x in diverse_top100}
                     and e["candidate_id"] not in honeypot_ids]
        needed = top_n - len(diverse_top100)
        diverse_top100.extend(remaining[:needed])
        diverse_top100.sort(key=lambda x: -x["blend_score"])

    final_top100 = diverse_top100[:top_n]

    # ── Assign ranks ─────────────────────────────────────────────────────────
    for rank, entry in enumerate(final_top100, 1):
        entry["rank"] = rank

    if verbose:
        print(f"\nFinal top {len(final_top100)} selected.")
        print(f"Score range: {final_top100[-1]['blend_score']:.2f} – "
              f"{final_top100[0]['blend_score']:.2f}")

    return final_top100
