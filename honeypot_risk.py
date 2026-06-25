"""
Computes a deterministic risk_score (0–100) for every candidate using 8 weighted signals
that flag fake or inflated profiles — this runs before training and produces the
honeypot_candidates.jsonl used by the Stage 1 filter.
"""

import json
import math
import os
import re
from datetime import date, datetime

# ── paths ──────────────────────────────────────────────────────────────────────
_HERE           = os.path.dirname(os.path.abspath(__file__))
_DATA           = os.path.join(_HERE, "India_runs_data_and_ai_challenge")
CANDIDATES_PATH = os.path.join(_DATA, "candidates.jsonl")
OUTPUT_PATH     = os.path.join(_HERE, "honeypot_candidates.jsonl")

TODAY = date.today()

# ── keyword sets ───────────────────────────────────────────────────────────────
AI_SKILL_NAMES = {
    "machine learning", "deep learning", "nlp", "natural language processing",
    "embeddings", "vector database", "faiss", "pinecone", "elasticsearch",
    "rag", "retrieval", "transformers", "pytorch", "tensorflow", "llm",
    "fine-tuning", "hugging face", "sentence-transformers", "bge", "e5",
    "ranking", "recommendation systems", "mlops", "milvus", "qdrant",
    "weaviate", "opensearch", "semantic search", "xgboost", "lightgbm",
    "scikit-learn", "sklearn", "computer vision", "speech recognition",
    "object detection", "cnn", "yolo", "lora", "qlora", "rlhf",
    "data science", "feature engineering", "weights & biases",
}

AI_WORK_KW = re.compile(
    r"machine.learning|deep.learning|\bnlp\b|embedding|retrieval|ranking"
    r"|vector.search|semantic.search|recommend|neural|transformer|\bllm\b"
    r"|fine.tun|pytorch|tensorflow|model.train|model.deploy|inference"
    r"|feature.engineer|data.scien|\bml\b|\bai\b|computer.vision"
    r"|object.detect|image.classif|speech.recogn",
    re.I,
)

OWNERSHIP_KW = re.compile(
    r"\bowned\b|\bled\b|architected|designed.the|built.the"
    r"|responsible.for|drove\b|founded|created.the|established",
    re.I,
)

DOMAIN_SETS = [
    {"computer vision", "image", "object detection", "segmentation", "yolo", "cnn"},
    {"nlp", "text", "language", "bert", "transformer", "ner", "sentiment", "llm"},
    {"finance", "accounting", "audit", "tax", "ledger", "balance sheet", "gst"},
    {"mechanical", "cad", "solidworks", "ansys", "fea", "manufacturing", "thermal"},
    {"sales", "crm", "marketing", "seo", "content", "brand", "campaign"},
    {"devops", "kubernetes", "docker", "ci/cd", "terraform", "ansible", "infra"},
    {"mobile", "android", "ios", "flutter", "react native", "swift", "kotlin"},
]

# ══════════════════════════════════════════════════════════════════════════════
# RAW FEATURE EXTRACTION  (8 features)
# ══════════════════════════════════════════════════════════════════════════════

def extract_raw_features(c: dict) -> dict:
    profile  = c["profile"]
    history  = c["career_history"]
    skills   = c["skills"]
    sig      = c["redrob_signals"]
    yoe      = float(profile["years_of_experience"])

    all_career_text = " ".join(
        f"{j.get('title','')} {j.get('description','')} {j.get('industry','')}"
        for j in history
    )

    # ── F1: ai_skill_vs_ai_work_gap ───────────────────────────────────────────
    # Count of advanced/expert AI skills — how many are evidenced in career text?
    ai_skill_count = sum(
        1 for s in skills
        if s["name"].lower() in AI_SKILL_NAMES
        and s.get("proficiency") in ("advanced", "expert")
    )
    ai_work_hits = len(AI_WORK_KW.findall(all_career_text))
    # Raw gap: each unverified AI skill adds 1. Capped at 10.
    if ai_skill_count == 0:
        f_ai_gap = 0.0
    else:
        unverified = max(0, ai_skill_count - ai_work_hits * 0.5)
        f_ai_gap   = min(10.0, unverified)   # 0-10 raw

    # ── F2: skill_assessment_consistency ──────────────────────────────────────
    # Fraction of assessments where score contradicts claimed proficiency
    assess_scores = sig.get("skill_assessment_scores", {})
    inconsistencies = 0
    checks = 0
    for s in skills:
        score = assess_scores.get(s["name"])
        if score is None:
            continue
        checks += 1
        prof = s.get("proficiency", "beginner")
        if   prof == "expert"   and score < 50: inconsistencies += 1
        elif prof == "advanced" and score < 35: inconsistencies += 1
        elif prof == "beginner" and score > 85: inconsistencies += 1
    f_assess = (inconsistencies / checks) if checks > 0 else 0.0   # 0-1 raw

    # ── F3: ownership_mismatch ────────────────────────────────────────────────
    # Strong ownership language but role/company doesn't support it
    ownership_hits = len(OWNERSHIP_KW.findall(all_career_text))
    company_sizes  = [j.get("company_size", "") for j in history]
    is_all_bigco   = all(cs == "10001+" for cs in company_sizes if cs)
    if is_all_bigco and ownership_hits >= 4 and yoe < 4:
        f_ownership = 1.0
    elif ownership_hits == 0 and yoe > 8:
        f_ownership = 0.5   # senior with zero ownership language
    else:
        f_ownership = 0.0   # 0-1 raw

    # ── F4: skills_per_year ───────────────────────────────────────────────────
    # Too many skills relative to experience. Normal ≈ 2-4/yr. Suspicious > 8/yr
    f_spy = len(skills) / max(yoe, 0.5)   # 0-∞ raw, cap at 15

    # ── F5: yoe_vs_career_gap ─────────────────────────────────────────────────
    # Claimed YoE vs actual career history months
    career_years = sum(j.get("duration_months", 0) for j in history) / 12
    f_yoe_gap    = abs(yoe - career_years)   # 0-∞ raw, cap at 10

    # ── F6: career_domain_jumps ───────────────────────────────────────────────
    # Excess distinct domain areas per year of experience
    domains_seen = set()
    for job in history:
        txt = (job.get("title","") + " " + job.get("description","") + " " +
               " ".join(s["name"] for s in skills)).lower()
        for i, dkws in enumerate(DOMAIN_SETS):
            if any(kw in txt for kw in dkws):
                domains_seen.add(i)
    excess_domains = max(0, len(domains_seen) - 2)   # >2 distinct domains = suspicious
    f_domain_jumps = excess_domains / max(yoe, 1)     # 0-∞ raw, cap at 5

    # ── F7: seniority_mismatch ────────────────────────────────────────────────
    title_lower = profile["current_title"].lower()
    is_senior   = bool(re.search(r"\b(senior|staff|principal|head|director|vp|lead)\b", title_lower))
    if   is_senior and yoe < 2: f_seniority = 2.0
    elif is_senior and yoe < 4: f_seniority = 1.0
    else:                       f_seniority = 0.0   # 0/1/2 raw

    # ── F8: expert_zero_dur_count ─────────────────────────────────────────────
    f_expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )   # 0-∞ raw, cap at 5

    return {
        "ai_skill_vs_ai_work_gap":      f_ai_gap,
        "skill_assessment_consistency": f_assess,
        "ownership_mismatch":           f_ownership,
        "skills_per_year":              f_spy,
        "yoe_vs_career_gap":            f_yoe_gap,
        "career_domain_jumps":          f_domain_jumps,
        "seniority_mismatch":           f_seniority,
        "expert_zero_dur_count":        f_expert_zero,
    }


# ══════════════════════════════════════════════════════════════════════════════
# NORMALISATION  →  0-1 per feature
# Cap values define what raw score maps to 1.0
# ══════════════════════════════════════════════════════════════════════════════

NORM_CAPS = {
    "ai_skill_vs_ai_work_gap":       7.0,   # real max in data is ~7
    "skill_assessment_consistency":  1.0,   # already 0-1
    "ownership_mismatch":            1.0,   # already 0-1
    "skills_per_year":              15.0,   # 15 skills/yr = 1.0
    "yoe_vs_career_gap":             0.5,   # real max in typical data ~0.2-0.5; >0.5 = very suspicious
    "career_domain_jumps":           3.0,   # real max ~3
    "seniority_mismatch":            2.0,   # max raw is 2.0
    "expert_zero_dur_count":         3.0,   # 3 expert+0dur = 1.0 (honeypot spec says >=3 is strong signal)
}

WEIGHTS = {
    "ai_skill_vs_ai_work_gap":      25,
    "skill_assessment_consistency": 20,
    "ownership_mismatch":           15,
    "skills_per_year":              10,
    "yoe_vs_career_gap":            10,
    "career_domain_jumps":          10,
    "seniority_mismatch":            5,
    "expert_zero_dur_count":         5,
}   # weights sum to 100


def compute_risk_score(raw: dict) -> tuple[float, dict]:
    """Normalises each raw feature to 0-1, applies weights, and returns the final 0-100 risk score."""
    normed = {}
    for feat, val in raw.items():
        cap  = NORM_CAPS[feat]
        normed[feat] = min(1.0, val / cap) if cap > 0 else 0.0

    risk = sum(WEIGHTS[feat] * normed[feat] for feat in WEIGHTS)
    risk = round(min(100.0, max(0.0, risk)), 2)
    return risk, normed

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("Loading candidates …")
    candidates = []
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    print(f"Loaded {len(candidates):,}")

    print("Computing risk scores …")
    scored = []
    for i, c in enumerate(candidates):
        raw            = extract_raw_features(c)
        risk, normed   = compute_risk_score(raw)

        # Which signals contributed significantly (normed > 0.3)
        triggers = [
            f"{feat}={round(normed[feat]*WEIGHTS[feat], 1)}pts"
            for feat in WEIGHTS
            if normed[feat] > 0.3
        ]

        scored.append({
            "candidate_id":    c["candidate_id"],
            "risk_score":      risk,
            "current_title":   c["profile"]["current_title"],
            "years_experience":c["profile"]["years_of_experience"],
            "current_company": c["profile"]["current_company"],
            "location":        c["profile"]["location"],
            "country":         c["profile"]["country"],
            "raw_features":    {k: round(float(v), 4) for k, v in raw.items()},
            "normed_features": {k: round(float(v), 4) for k, v in normed.items()},
            "score_breakdown": {
                feat: round(WEIGHTS[feat] * normed[feat], 2)
                for feat in WEIGHTS
            },
            "top_triggers":    triggers,
        })

        if (i + 1) % 20000 == 0:
            print(f"  … {i+1:,}")

    # Sort by risk_score descending
    scored.sort(key=lambda x: -x["risk_score"])

    # Distribution
    print("\nRisk score distribution:")
    buckets = [(90,100),(70,90),(50,70),(30,50),(0,30)]
    for lo, hi in buckets:
        count = sum(1 for s in scored if lo <= s["risk_score"] < hi)
        bar   = "█" * (count // 500)
        print(f"  {lo:>3}-{hi:<3}:  {count:>7,}  {bar}")

    # Write output — top 500 or all above 50, whichever is smaller
    above_50  = [s for s in scored if s["risk_score"] >= 50]
    to_write  = above_50[:500] if len(above_50) >= 500 else scored[:500]
    cutoff    = to_write[-1]["risk_score"]

    print(f"\nCandidates with risk_score >= 50: {len(above_50):,}")
    print(f"Writing top {len(to_write)} to {OUTPUT_PATH}")
    print(f"Score range in output: {to_write[0]['risk_score']} → {cutoff}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for rank, s in enumerate(to_write, 1):
            s["rank"] = rank
            out.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"\nSaved: {OUTPUT_PATH}")

    # Print top 30
    print("\n" + "="*90)
    print(f"TOP 30 HIGHEST RISK CANDIDATES")
    print("="*90)
    print(f"{'Rank':<5} {'candidate_id':<14} {'Risk':>6}  {'Title':<30} {'YoE':>5}  Top Triggers")
    print("-"*90)
    for s in to_write[:30]:
        triggers_short = " | ".join(s["top_triggers"][:3])
        print(f"{s['rank']:<5} {s['candidate_id']:<14} {s['risk_score']:>6.1f}  "
              f"{s['current_title']:<30} {s['years_experience']:>5}  {triggers_short}")

    # Score breakdown for rank #1
    print(f"\nScore breakdown for #{to_write[0]['candidate_id']}:")
    for feat, pts in sorted(to_write[0]["score_breakdown"].items(), key=lambda x: -x[1]):
        if pts > 0:
            bar = "█" * int(pts / 2)
            print(f"  {feat:<35} {pts:>6.2f} pts  {bar}")


if __name__ == "__main__":
    main()
