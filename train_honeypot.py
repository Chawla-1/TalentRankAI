"""
Trains a Random Forest honeypot classifier on 13 features extracted from candidate profiles,
using auto-labeling + synthetic examples to build training data without manual annotation —
the output model and honeypot_candidates.jsonl feed directly into the Stage 1 filter.
"""

import copy
import json
import math
import os
import random
import re
from datetime import date, datetime

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

# ── paths ──────────────────────────────────────────────────────────────────────
_HERE           = os.path.dirname(os.path.abspath(__file__))
_DATA           = os.path.join(_HERE, "India_runs_data_and_ai_challenge")
CANDIDATES_PATH = os.path.join(_DATA, "candidates.jsonl")
MODELS_DIR      = os.path.join(_HERE, "models")
MODEL_PATH      = os.path.join(MODELS_DIR, "honeypot_model.pkl")
FEATURES_PATH   = os.path.join(MODELS_DIR, "honeypot_features.json")

os.makedirs(MODELS_DIR, exist_ok=True)
TODAY = date.today()
random.seed(42)
np.random.seed(42)

# ── domain keyword sets ────────────────────────────────────────────────────────
AI_SKILL_NAMES = {
    "machine learning", "deep learning", "nlp", "natural language processing",
    "embeddings", "vector database", "faiss", "pinecone", "elasticsearch",
    "rag", "retrieval", "transformers", "pytorch", "tensorflow", "llm",
    "fine-tuning", "hugging face", "sentence-transformers", "bge", "e5",
    "ranking", "recommendation systems", "mlops", "milvus", "qdrant",
    "weaviate", "opensearch", "semantic search", "xgboost", "lightgbm",
    "scikit-learn", "sklearn", "computer vision", "speech recognition",
}
AI_WORK_KW = re.compile(
    r"machine.learning|deep.learning|\bnlp\b|embedding|retrieval|ranking"
    r"|vector.search|semantic.search|recommend|neural|transformer|\bllm\b"
    r"|fine.tun|pytorch|tensorflow|model.train|model.deploy|inference"
    r"|feature.engineer|data.science|\bml\b|\bai\b",
    re.I,
)
OWNERSHIP_KW = re.compile(
    r"\bowned\b|\bled\b|architected|designed.the|built.the"
    r"|responsible.for|drove\b|founded|created.the|established",
    re.I,
)
DOMAIN_SETS = [
    {"computer vision", "image", "cv", "object detection", "segmentation"},
    {"nlp", "text", "language", "bert", "transformers", "ner", "sentiment"},
    {"finance", "accounting", "audit", "tax", "ledger", "balance sheet"},
    {"mechanical", "cad", "solidworks", "ansys", "fea", "manufacturing"},
    {"sales", "crm", "marketing", "seo", "content", "brand"},
    {"devops", "kubernetes", "docker", "ci/cd", "terraform", "ansible"},
]

# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def text_entropy(text: str) -> float:
    """Shannon entropy of character bigrams — low = repetitive/templated."""
    if not text or len(text) < 10:
        return 0.0
    bigrams = [text[i:i+2] for i in range(len(text) - 1)]
    counts: dict[str, int] = {}
    for bg in bigrams:
        counts[bg] = counts.get(bg, 0) + 1
    total = len(bigrams)
    return round(-sum((c/total) * math.log2(c/total) for c in counts.values()), 4)


def word_overlap(a: str, b: str) -> float:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


# ══════════════════════════════════════════════════════════════════════════════
# 13-FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

FEATURE_NAMES = [
    # Tier 1
    "skill_career_overlap",
    "ai_skill_vs_ai_work_gap",
    "seniority_mismatch",
    "timeline_flag",
    "yoe_vs_career_gap",
    # Tier 2
    "expert_zero_dur_count",
    "skill_assessment_consistency",
    "ownership_mismatch",
    "skills_per_year",
    # Tier 3
    "career_domain_jumps",
    "desc_entropy",
    "summary_entropy",
    "signal_perfection_score",
]


def extract_features(c: dict) -> list[float]:
    profile  = c["profile"]
    history  = c["career_history"]
    skills   = c["skills"]
    sig      = c["redrob_signals"]
    yoe      = float(profile["years_of_experience"])

    all_career_text = " ".join(
        f"{j.get('title','')} {j.get('description','')} {j.get('industry','')}"
        for j in history
    )
    all_career_lower = all_career_text.lower()

    # ── TIER 1 ────────────────────────────────────────────────────────────────

    # F1: skill_career_overlap (FIXED — domain-based, not literal word match)
    # Group skills into domains and check if the career text mentions that domain.
    # A "Frontend Engineer" whose career says "built user interfaces" matches
    # React/Vue skills even without the exact words.
    SKILL_DOMAIN_PATTERNS = {
        "frontend":    re.compile(r"frontend|ui\b|user.interface|web.app|react|vue|angular|html|css|component", re.I),
        "backend":     re.compile(r"backend|api\b|microservice|server.side|rest\b|grpc|django|fastapi|spring|node\.js|flask\b", re.I),
        "data_eng":    re.compile(r"pipeline|etl\b|data.engineer|airflow|spark\b|kafka|dbt\b|warehouse|databricks|flink", re.I),
        "ml_ai":       re.compile(r"machine.learning|deep.learning|\bml\b|\bai\b|model|neural|pytorch|tensorflow|embedding|nlp|recommendation|search|ranking|retrieval", re.I),
        "cloud":       re.compile(r"cloud|aws\b|azure\b|gcp\b|kubernetes|docker|terraform|infrastructure|devops", re.I),
        "data_sci":    re.compile(r"data.scien|analysis|analytics|visualization|tableau|power.bi|statistics|forecasting", re.I),
        "mobile":      re.compile(r"mobile|android|ios|flutter|react.native|swift|kotlin", re.I),
        "security":    re.compile(r"security|cybersec|penetration|compliance|audit|soc\b", re.I),
        "general_sw":  re.compile(r"software|develop|engineer|coding|programming|architect|system|platform|product", re.I),
    }
    SKILL_TO_DOMAIN = {
        # frontend
        "react": "frontend", "vue.js": "frontend", "angular": "frontend",
        "html": "frontend", "css": "frontend", "tailwind": "frontend",
        "next.js": "frontend", "typescript": "frontend", "javascript": "frontend",
        "redux": "frontend", "webpack": "frontend", "figma": "frontend",
        # backend
        "django": "backend", "fastapi": "backend", "flask": "backend",
        "spring boot": "backend", "node.js": "backend", "rest apis": "backend",
        "grpc": "backend", "graphql": "backend", ".net": "backend",
        "java": "backend", "go": "backend", "rust": "backend",
        # data engineering
        "airflow": "data_eng", "spark": "data_eng", "kafka": "data_eng",
        "databricks": "data_eng", "dbt": "data_eng", "apache beam": "data_eng",
        "apache flink": "data_eng", "etl": "data_eng", "bigquery": "data_eng",
        "snowflake": "data_eng", "data pipelines": "data_eng", "redshift": "data_eng",
        # ml/ai
        "pytorch": "ml_ai", "tensorflow": "ml_ai", "machine learning": "ml_ai",
        "deep learning": "ml_ai", "nlp": "ml_ai", "embeddings": "ml_ai",
        "faiss": "ml_ai", "pinecone": "ml_ai", "milvus": "ml_ai",
        "qdrant": "ml_ai", "transformers": "ml_ai", "llm": "ml_ai",
        "fine-tuning": "ml_ai", "hugging face": "ml_ai", "rag": "ml_ai",
        "recommendation systems": "ml_ai", "ranking": "ml_ai",
        "xgboost": "ml_ai", "scikit-learn": "ml_ai", "sklearn": "ml_ai",
        "computer vision": "ml_ai", "yolo": "ml_ai", "cnn": "ml_ai",
        "semantic search": "ml_ai", "qlora": "ml_ai", "lora": "ml_ai",
        "weights & biases": "ml_ai", "bentoml": "ml_ai",
        # cloud/devops
        "aws": "cloud", "azure": "cloud", "gcp": "cloud",
        "kubernetes": "cloud", "docker": "cloud", "terraform": "cloud",
        "ci/cd": "cloud", "ansible": "cloud",
        # data science
        "sql": "data_sci", "excel": "data_sci", "tableau": "data_sci",
        "forecasting": "data_sci", "statistical modeling": "data_sci",
        # mobile
        "flutter": "mobile", "android": "mobile", "ios": "mobile",
        # databases
        "mongodb": "backend", "redis": "backend", "postgresql": "backend",
        "mysql": "backend", "elasticsearch": "ml_ai",
    }

    # Check domain overlap: for each skill, find its domain, then check if
    # career text contains domain-level evidence
    career_domain_hits = set()
    for domain, pattern in SKILL_DOMAIN_PATTERNS.items():
        if pattern.search(all_career_text):
            career_domain_hits.add(domain)

    matched_domain = 0
    for s in skills:
        skill_domain = SKILL_TO_DOMAIN.get(s["name"].lower())
        if skill_domain and skill_domain in career_domain_hits:
            matched_domain += 1
        elif skill_domain is None:
            # Unknown skill — check literal word match as fallback
            words = [w for w in s["name"].lower().split() if len(w) > 3]
            if any(w in all_career_lower for w in words):
                matched_domain += 1

    f1_skill_career_overlap = matched_domain / max(len(skills), 1)

    # F2: ai_skill_vs_ai_work_gap
    # High AI skill count but zero AI-related words in career history
    ai_skill_count = sum(
        1 for s in skills
        if s["name"].lower() in AI_SKILL_NAMES
        and s.get("proficiency") in ("advanced", "expert")
    )
    ai_work_hits = len(AI_WORK_KW.findall(all_career_text))
    # Gap = many AI skills claimed, no AI work evidence
    if ai_skill_count >= 3 and ai_work_hits == 0:
        f2_ai_gap = float(ai_skill_count)  # bigger gap = more suspicious
    elif ai_skill_count > 0:
        f2_ai_gap = max(0.0, ai_skill_count - ai_work_hits * 0.5)
    else:
        f2_ai_gap = 0.0

    # F3: seniority_mismatch
    # Senior/Principal title with very low YoE
    title_lower = profile["current_title"].lower()
    is_senior = bool(re.search(r"\b(senior|staff|principal|head|director|vp|lead)\b", title_lower))
    if is_senior and yoe < 2:
        f3_seniority_mismatch = 2.0    # very suspicious
    elif is_senior and yoe < 4:
        f3_seniority_mismatch = 1.0    # somewhat suspicious
    else:
        f3_seniority_mismatch = 0.0

    # F4: timeline_flag
    # Count jobs where duration_months disagrees with start/end dates by >6 months
    timeline_violations = 0
    for job in history:
        try:
            start = datetime.strptime(job["start_date"], "%Y-%m-%d").date()
            end   = datetime.strptime(job["end_date"], "%Y-%m-%d").date() \
                    if job.get("end_date") else TODAY
            actual  = (end.year - start.year) * 12 + (end.month - start.month)
            claimed = job.get("duration_months", 0)
            if abs(actual - claimed) > 6:
                timeline_violations += 1
        except Exception:
            pass
    f4_timeline_flag = float(timeline_violations)

    # F5: yoe_vs_career_gap
    # Absolute difference between claimed YoE and sum of career history months / 12
    career_years = sum(j.get("duration_months", 0) for j in history) / 12
    f5_yoe_gap   = abs(yoe - career_years)

    # ── TIER 2 ────────────────────────────────────────────────────────────────

    # F6: expert_zero_dur_count
    # Number of "expert" skills with duration_months == 0
    f6_expert_zero = sum(
        1 for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 1) == 0
    )

    # F7: skill_assessment_consistency
    # If they took an assessment, does score match proficiency?
    # expert claimed → expect score > 70; if score < 50 = inconsistent
    assess_scores = sig.get("skill_assessment_scores", {})
    inconsistencies = 0
    checks = 0
    for s in skills:
        name  = s["name"]
        score = assess_scores.get(name)
        if score is None:
            continue
        checks += 1
        prof  = s.get("proficiency", "beginner")
        if prof == "expert"       and score < 50:  inconsistencies += 1
        elif prof == "advanced"   and score < 35:  inconsistencies += 1
        elif prof == "beginner"   and score > 85:  inconsistencies += 1   # beginner scoring expert
    # FIXED: proportional — 1 bad out of 3 assessments = 0.33, not 1.0
    f7_assess_inconsistency = (inconsistencies / checks) if checks > 0 else 0.0

    # F8: ownership_mismatch
    # Uses strong ownership language but at a role/company where that doesn't make sense
    ownership_hits  = len(OWNERSHIP_KW.findall(all_career_text))
    company_sizes   = [j.get("company_size", "") for j in history]
    is_all_bigco    = all(cs == "10001+" for cs in company_sizes if cs)
    if is_all_bigco and ownership_hits >= 4 and yoe < 4:
        f8_ownership_mismatch = 1.0
    elif ownership_hits == 0 and yoe > 8:
        f8_ownership_mismatch = 0.5    # very senior but never led/owned anything = mild flag
    else:
        f8_ownership_mismatch = 0.0

    # F9: skills_per_year
    # Too many skills relative to experience
    f9_skills_per_year = len(skills) / max(yoe, 0.5)

    # ── TIER 3 ────────────────────────────────────────────────────────────────

    # F10: career_domain_jumps
    # Count distinct domain clusters — 4+ unrelated domains in <5 yrs is suspicious
    domains_seen = set()
    for job in history:
        text_lower = (job.get("title","") + " " + job.get("description","") + " " +
                      " ".join(s["name"] for s in skills)).lower()
        for i, domain_kws in enumerate(DOMAIN_SETS):
            if any(kw in text_lower for kw in domain_kws):
                domains_seen.add(i)
    domain_count = len(domains_seen)
    # Penalise only if many domains packed into short career
    f10_domain_jumps = max(0.0, domain_count - 2) / max(yoe, 1)  # excess domains per year

    # F11: desc_entropy
    # Average Shannon entropy of career descriptions — low = copy-paste
    descs = [j.get("description", "") for j in history if j.get("description")]
    f11_desc_entropy = sum(text_entropy(d) for d in descs) / max(len(descs), 1)

    # F12: summary_entropy
    f12_summary_entropy = text_entropy(profile.get("summary", ""))

    # F13: signal_perfection_score
    # Count how many behavioral signals are suspiciously round
    def is_round(v: float) -> bool:
        return v in (0.0, 0.25, 0.5, 0.75, 1.0, -1.0)

    round_count = 0
    for field in [
        sig.get("recruiter_response_rate", 0.5),
        sig.get("interview_completion_rate", 0.5),
        sig.get("offer_acceptance_rate", -1),
        sig.get("profile_completeness_score", 50) / 100,
        sig.get("avg_response_time_hours", 48) / 168,
    ]:
        if is_round(round(float(field), 2)):
            round_count += 1
    # Also flag if ALL engagement signals are maxed
    all_maxed = (
        sig.get("recruiter_response_rate", 0) >= 0.98 and
        sig.get("interview_completion_rate", 0) >= 0.98 and
        sig.get("offer_acceptance_rate", -1) >= 0.98
    )
    f13_signal_perfection = float(round_count) + (2.0 if all_maxed else 0.0)

    return [
        f1_skill_career_overlap,      # Tier 1
        f2_ai_gap,
        f3_seniority_mismatch,
        f4_timeline_flag,
        f5_yoe_gap,
        f6_expert_zero,               # Tier 2
        f7_assess_inconsistency,
        f8_ownership_mismatch,
        f9_skills_per_year,
        f10_domain_jumps,             # Tier 3
        f11_desc_entropy,
        f12_summary_entropy,
        f13_signal_perfection,
    ]

# ══════════════════════════════════════════════════════════════════════════════
# AUTO-LABELING
# ══════════════════════════════════════════════════════════════════════════════

def auto_label(feats: list[float]) -> int | None:
    """
    Returns 0 (real), 1 (honeypot), or None (ambiguous/excluded).
    Requires at least one Tier 1 signal to fire before labeling anything as a honeypot.
    """
    f = dict(zip(FEATURE_NAMES, feats))
    hp_score   = 0
    ok_score   = 0
    tier1_fired = 0   # count of Tier 1 signals that fired

    # Tier 1 — strong signals (2 pts each, tracked separately)
    if f["yoe_vs_career_gap"]        > 5:    hp_score += 2; tier1_fired += 1
    if f["timeline_flag"]            >= 2:   hp_score += 2; tier1_fired += 1
    if f["ai_skill_vs_ai_work_gap"]  >= 4:   hp_score += 2; tier1_fired += 1
    if f["seniority_mismatch"]       == 2.0: hp_score += 2; tier1_fired += 1
    if f["skill_career_overlap"]     < 0.10: hp_score += 1  # weakened — no longer counts as tier1_fired alone

    # Tier 2 — medium signals (1.5 pts each, only count if tier1 also fired)
    if f["expert_zero_dur_count"]       >= 3:   hp_score += 1.5
    if f["skill_assessment_consistency"]> 0.8:  hp_score += 1.5  # FIXED threshold: 0.8 not 0.5
    if f["ownership_mismatch"]          == 1.0: hp_score += 1.5
    if f["skills_per_year"]             > 8:    hp_score += 1.0

    # Tier 3 — soft signals (1 pt each)
    if f["desc_entropy"]             < 2.5:  hp_score += 1.0
    if f["summary_entropy"]          < 2.5:  hp_score += 1.0
    if f["signal_perfection_score"]  >= 4:   hp_score += 1.0
    if f["career_domain_jumps"]      > 1.5:  hp_score += 0.5

    # Real signals
    if f["yoe_vs_career_gap"]        <= 1.5: ok_score += 2
    if f["skill_career_overlap"]     > 0.35: ok_score += 2
    if f["timeline_flag"]            == 0:   ok_score += 1
    if f["expert_zero_dur_count"]    == 0:   ok_score += 1
    if f["desc_entropy"]             > 4.0:  ok_score += 1

    # FIXED: Must have at least one Tier 1 signal firing to be labeled honeypot
    if hp_score >= 3.0 and tier1_fired >= 1:
        return 1    # honeypot
    elif ok_score >= 5 and hp_score == 0:
        return 0    # real
    else:
        return None # ambiguous


# ══════════════════════════════════════════════════════════════════════════════
# SYNTHETIC HONEYPOT GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def make_synthetic_honeypot(c: dict) -> dict:
    """Creates a perturbed copy of a real candidate with one of 7 honeypot patterns injected."""
    fake = copy.deepcopy(c)
    perturbation = random.choice([
        "expert_zero", "yoe_inflation", "duplicate_descs",
        "impossible_tenure", "all_perfect_signals",
        "skill_stuffing", "ai_skill_no_work",
    ])

    if perturbation == "expert_zero":
        for s in fake["skills"][:5]:
            s["proficiency"]    = "expert"
            s["duration_months"]= 0
            s["endorsements"]   = 0

    elif perturbation == "yoe_inflation":
        fake["profile"]["years_of_experience"] = min(
            50, fake["profile"]["years_of_experience"] * 3 + 6
        )

    elif perturbation == "duplicate_descs":
        if fake["career_history"]:
            base = fake["career_history"][0].get("description", "placeholder text")
            for job in fake["career_history"]:
                job["description"] = base

    elif perturbation == "impossible_tenure":
        for job in fake["career_history"]:
            job["duration_months"] = job.get("duration_months", 12) * 5

    elif perturbation == "all_perfect_signals":
        sig = fake["redrob_signals"]
        sig["recruiter_response_rate"]   = 1.0
        sig["interview_completion_rate"] = 1.0
        sig["offer_acceptance_rate"]     = 1.0
        sig["profile_completeness_score"]= 100.0

    elif perturbation == "skill_stuffing":
        ai_skills = [
            {"name": n, "proficiency": "expert", "endorsements": 0, "duration_months": 0}
            for n in ["Python", "PyTorch", "TensorFlow", "FAISS", "Elasticsearch",
                      "Machine Learning", "Deep Learning", "NLP", "RAG", "Pinecone",
                      "Transformers", "LLM", "Fine-tuning", "Milvus", "Qdrant"]
        ]
        fake["skills"] = ai_skills + fake["skills"]

    elif perturbation == "ai_skill_no_work":
        # Inject AI skills but replace all career descriptions with non-AI content
        for s in fake["skills"][:6]:
            s["name"]        = random.choice(["PyTorch", "FAISS", "Embeddings", "RAG", "NLP", "LLM"])
            s["proficiency"] = "expert"
            s["duration_months"] = random.randint(12, 48)
        for job in fake["career_history"]:
            job["description"] = (
                "Managed vendor relationships and coordinated with stakeholders. "
                "Prepared reports and maintained documentation. "
                "Assisted team with administrative tasks and logistics."
            )
            job["title"]   = "Operations Manager"
            job["industry"]= "Manufacturing"

    return fake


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

    # Step 1: Extract all features
    print("Extracting 13-feature vectors …")
    all_feats = []
    for i, c in enumerate(candidates):
        all_feats.append(extract_features(c))
        if (i + 1) % 20000 == 0:
            print(f"  … {i+1:,}")

    # Step 2: Auto-label
    print("Auto-labeling …")
    X_lab, y_lab = [], []
    counts = {0: 0, 1: 0, None: 0}
    real_candidates = []

    for c, feats in zip(candidates, all_feats):
        label = auto_label(feats)
        counts[label] += 1
        if label is not None:
            X_lab.append(feats)
            y_lab.append(label)
        if label == 0:
            real_candidates.append(c)

    print(f"  Real (0):      {counts[0]:,}")
    print(f"  Honeypot (1):  {counts[1]:,}")
    print(f"  Ambiguous:     {counts[None]:,}  (excluded)")

    # Step 3: Synthetic honeypots
    print("Generating synthetic honeypots …")
    n_synth = min(600, len(real_candidates))
    for rc in random.sample(real_candidates, n_synth):
        fake  = make_synthetic_honeypot(rc)
        feats = extract_features(fake)
        X_lab.append(feats)
        y_lab.append(1)
    print(f"  Synthetic added: {n_synth}  |  Total: {len(X_lab):,}")
    print(f"  Balance — real: {y_lab.count(0):,}  honeypot: {y_lab.count(1):,}")

    # Step 4: Train
    X = np.array(X_lab, dtype=np.float32)
    y = np.array(y_lab, dtype=np.int32)

    # Tier-aware sample weights — Tier 1 features drive higher penalties
    # We encode this via class_weight + feature importance guidance to the RF
    print("\nTraining Random Forest (200 trees) …")
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )),
    ])

    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="f1", n_jobs=-1)
    print(f"  5-fold CV F1: {scores.mean():.3f} ± {scores.std():.3f}")

    model.fit(X, y)
    y_pred = model.predict(X)
    print("\nClassification report (training set):")
    print(classification_report(y, y_pred, target_names=["real", "honeypot"]))

    # Feature importance
    importances = model.named_steps["clf"].feature_importances_
    ranked = sorted(zip(FEATURE_NAMES, importances), key=lambda x: -x[1])
    print("Feature importances:")
    tier_labels = {
        "skill_career_overlap": "T1", "ai_skill_vs_ai_work_gap": "T1",
        "seniority_mismatch": "T1", "timeline_flag": "T1", "yoe_vs_career_gap": "T1",
        "expert_zero_dur_count": "T2", "skill_assessment_consistency": "T2",
        "ownership_mismatch": "T2", "skills_per_year": "T2",
        "career_domain_jumps": "T3", "desc_entropy": "T3",
        "summary_entropy": "T3", "signal_perfection_score": "T3",
    }
    for fname, imp in ranked:
        tier = tier_labels.get(fname, "  ")
        bar  = "█" * int(imp * 100)
        print(f"  [{tier}] {fname:<35} {imp:.4f}  {bar}")

    # Score all 100K
    print("\nScoring all 100K candidates …")
    X_all   = np.array(all_feats, dtype=np.float32)
    probs   = model.predict_proba(X_all)[:, 1]

    for thresh in (0.3, 0.5, 0.7, 0.9):
        n = sum(1 for p in probs if p > thresh)
        print(f"  P(honeypot) > {thresh:.1f}: {n:,}")

    # Top 20 most suspicious
    top20 = sorted(enumerate(probs), key=lambda x: -x[1])[:20]
    print("\nTop 20 most suspicious:")
    for idx, prob in top20:
        print(f"  {candidates[idx]['candidate_id']}  P={prob:.3f}  "
              f"title={candidates[idx]['profile']['current_title']}")

    # Save
    joblib.dump(model, MODEL_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump({
            "feature_names":          FEATURE_NAMES,
            "feature_importances":    {k: float(v) for k, v in ranked},
            "recommended_threshold":  0.70,
            "hard_exclude_threshold": 0.90,
            "cv_f1_mean":             float(scores.mean()),
            "cv_f1_std":              float(scores.std()),
            "label_counts":           {str(k): v for k, v in counts.items()},
        }, f, indent=2)

    print(f"\nSaved: {MODEL_PATH}")
    print(f"Saved: {FEATURES_PATH}")

    # Write honeypot candidates file
    # Sort all candidates by P(honeypot) descending, cap at top 500
    sorted_by_prob = sorted(
        [(candidates[i], float(probs[i]), all_feats[i]) for i in range(len(candidates))],
        key=lambda x: -x[1]
    )

    HONEYPOT_PATH = os.path.join(_HERE, "honeypot_candidates.jsonl")
    threshold     = 0.70
    above_thresh  = [x for x in sorted_by_prob if x[1] > threshold]
    to_write      = above_thresh[:500]   # cap at 500

    print(f"\nCandidates with P(honeypot) > {threshold}: {len(above_thresh):,}")
    print(f"Writing top {len(to_write)} to honeypot_candidates.jsonl …")

    with open(HONEYPOT_PATH, "w", encoding="utf-8") as out:
        for cand, prob, feats in to_write:
            feat_dict = dict(zip(FEATURE_NAMES, feats))
            out.write(json.dumps({
                "candidate_id":        cand["candidate_id"],
                "honeypot_prob":       round(prob, 4),
                "current_title":       cand["profile"]["current_title"],
                "years_experience":    cand["profile"]["years_of_experience"],
                "current_company":     cand["profile"]["current_company"],
                "location":            cand["profile"]["location"],
                "features":            {k: round(float(v), 4) for k, v in feat_dict.items()},
                "triggered_signals":   [
                    fn for fn in FEATURE_NAMES
                    if (fn == "skill_career_overlap"        and feat_dict[fn] < 0.10) or
                       (fn == "ai_skill_vs_ai_work_gap"     and feat_dict[fn] >= 4) or
                       (fn == "seniority_mismatch"          and feat_dict[fn] >= 1.0) or
                       (fn == "timeline_flag"               and feat_dict[fn] >= 2) or
                       (fn == "yoe_vs_career_gap"           and feat_dict[fn] > 5) or
                       (fn == "expert_zero_dur_count"       and feat_dict[fn] >= 3) or
                       (fn == "skill_assessment_consistency" and feat_dict[fn] > 0.8) or
                       (fn == "ownership_mismatch"          and feat_dict[fn] >= 1.0) or
                       (fn == "skills_per_year"             and feat_dict[fn] > 8) or
                       (fn == "career_domain_jumps"         and feat_dict[fn] > 1.5) or
                       (fn == "desc_entropy"                and feat_dict[fn] < 2.5) or
                       (fn == "summary_entropy"             and feat_dict[fn] < 2.5) or
                       (fn == "signal_perfection_score"     and feat_dict[fn] >= 4)
                ],
            }, ensure_ascii=False) + "\n")

    print(f"Saved: {HONEYPOT_PATH}")

    # Quick summary of top 20
    print(f"\nTop 20 honeypot candidates:")
    print(f"{'Rank':<5} {'candidate_id':<14} {'P(hp)':>6}  {'Title':<30} {'YoE':>5}  Signals")
    for rank, (cand, prob, feats) in enumerate(to_write[:20], 1):
        feat_dict = dict(zip(FEATURE_NAMES, feats))
        sigs = [fn[:12] for fn in FEATURE_NAMES
                if (fn == "yoe_vs_career_gap" and feat_dict[fn] > 5) or
                   (fn == "timeline_flag" and feat_dict[fn] >= 2) or
                   (fn == "ai_skill_vs_ai_work_gap" and feat_dict[fn] >= 4) or
                   (fn == "expert_zero_dur_count" and feat_dict[fn] >= 3) or
                   (fn == "seniority_mismatch" and feat_dict[fn] >= 2)]
        print(f"{rank:<5} {cand['candidate_id']:<14} {prob:>6.3f}  "
              f"{cand['profile']['current_title']:<30} "
              f"{cand['profile']['years_of_experience']:>5}  {sigs}")


if __name__ == "__main__":
    main()
