"""
Stage 2 of the pipeline — scores each candidate across 7 weighted dimensions (skill match,
career history, experience, industry, seniority, education, platform signals) then applies
multiplicative and subtractive penalties to produce a final 0–100 rule-based score.
"""

import re
from datetime import date, datetime

# ══════════════════════════════════════════════════════════════════════════════
# KEYWORD TIERS  (from roadmap Phase 2)
# ══════════════════════════════════════════════════════════════════════════════

TIER1_SKILLS = {
    # Embeddings & retrieval
    "embeddings", "embedding", "vector search", "semantic search",
    "dense retrieval", "sparse retrieval", "hybrid retrieval", "hybrid search",
    "vector database", "vector store",
    # Specific tools
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "annoy", "hnsw",
    "sentence-transformers", "sentence transformers",
    "bge", "e5", "all-minilm", "openai embeddings",
    # Core skills
    "python", "retrieval", "ranking", "ranker",
    "recommendation", "recommender", "recommender system", "recommendation system",
    # Evaluation
    "ndcg", "mrr", "map", "evaluation framework",
    "offline evaluation", "online evaluation", "a/b test", "a/b testing",
    # Production ML
    "production ml", "mlops", "model serving", "model deployment",
    "feature store", "ml pipeline",
}

TIER2_SKILLS = {
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "llm fine-tuning",
    "learning to rank", "ltr", "lambdamart", "ranknet",
    "distributed systems", "inference optimization", "latency", "throughput",
    "hr tech", "hrtech", "recruiting tech", "talent marketplace",
    "open source", "github", "pytorch", "tensorflow", "transformers",
    "hugging face", "huggingface", "rag", "llm", "gpt", "bert",
    "xgboost", "lightgbm", "sklearn", "scikit-learn",
    "natural language processing", "nlp",
    "information retrieval", "ir",
    "search engine", "search system",
}

NEGATIVE_SKILLS = {
    "langchain", "llamaindex", "openai api", "gpt wrapper",
    "computer vision", "cv", "object detection", "image classification",
    "speech recognition", "text to speech", "tts", "robotics", "ros",
}

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware", "ltimindtree",
    "mindtree", "ibm global", "deloitte", "kpmg", "pwc",
}

PRODUCT_INDUSTRIES = {
    "ai/ml", "saas", "fintech", "e-commerce", "edtech", "adtech",
    "food delivery", "insurance tech", "healthtech", "media tech",
    "gaming", "software", "technology",
}

PRODUCTION_KW = re.compile(
    r"production|deployed|shipping|shipped|real.users|at.scale|millions|"
    r"latency|throughput|serving|inference|feature.store|a/b.test|"
    r"online.eval|monitoring|drift",
    re.I,
)
RETRIEVAL_KW = re.compile(
    r"retrieval|vector.search|semantic.search|embedding|faiss|pinecone|"
    r"elasticsearch|opensearch|weaviate|qdrant|milvus|ann\b|hnsw|"
    r"ranking|recommendation|recommender|search.system|search.engine",
    re.I,
)
ONLY_LANGCHAIN_KW = re.compile(
    r"langchain|llamaindex|openai.api|gpt-4|gpt.wrapper", re.I
)
CV_SPEECH_KW = re.compile(
    r"computer.vision|object.detect|image.classif|speech.recogn|"
    r"robotics|\bros\b|text.to.speech|\btts\b",
    re.I,
)

TODAY = date.today()


def _days_since(date_str: str) -> int:
    try:
        return (TODAY - datetime.strptime(date_str, "%Y-%m-%d").date()).days
    except Exception:
        return 999


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 1: SKILL MATCH  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

PROFICIENCY_WEIGHT = {"expert": 1.0, "advanced": 0.8, "intermediate": 0.5, "beginner": 0.2}

def _skill_match(c: dict) -> float:
    skills = c.get("skills", [])
    sig    = c["redrob_signals"]
    assess = sig.get("skill_assessment_scores", {})

    t1_score = 0.0
    t2_score = 0.0
    neg_count = 0

    for s in skills:
        name  = s["name"].lower()
        prof  = PROFICIENCY_WEIGHT.get(s.get("proficiency", "beginner"), 0.2)
        dur   = s.get("duration_months", 0)
        endr  = s.get("endorsements", 0)
        assess_score = assess.get(s["name"])

        # Duration trust multiplier: <6mo = 0.3, 6-24mo = 0.7, >24mo = 1.0
        if dur < 6:
            dur_mult = 0.3
        elif dur < 24:
            dur_mult = 0.7
        else:
            dur_mult = 1.0

        # Endorsement bonus
        end_bonus = min(0.2, endr / 50)

        # Assessment verification bonus
        assess_bonus = 0.0
        if assess_score is not None and assess_score >= 70:
            assess_bonus = 0.15

        skill_val = (prof + end_bonus + assess_bonus) * dur_mult

        if name in TIER1_SKILLS or any(t in name for t in TIER1_SKILLS):
            t1_score += skill_val
        elif name in TIER2_SKILLS or any(t in name for t in TIER2_SKILLS):
            t2_score += skill_val * 0.5

        if name in NEGATIVE_SKILLS or any(n in name for n in NEGATIVE_SKILLS):
            neg_count += 1

    raw = t1_score * 15 + t2_score * 8
    # Penalise if negative skills present and no Tier 1 to balance them
    if neg_count > 0 and t1_score < 1.0:
        raw *= 0.4

    return _clamp(raw)


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 2: CAREER HISTORY RELEVANCE  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

AI_TITLES = {
    "ai engineer", "ml engineer", "machine learning engineer",
    "senior ai engineer", "senior ml engineer", "senior machine learning engineer",
    "nlp engineer", "applied scientist", "research engineer",
    "mlops engineer", "data scientist", "search engineer",
    "recommendation engineer", "ranking engineer",
    "junior ml engineer", "junior ai engineer",
}

def _career_relevance(c: dict) -> float:
    history = c.get("career_history", [])
    total_score = 0.0

    for i, job in enumerate(history):
        title    = job.get("title", "").lower()
        desc     = job.get("description", "")
        industry = job.get("industry", "").lower()
        company  = job.get("company", "").lower()
        dur      = job.get("duration_months", 0)
        is_curr  = job.get("is_current", False)

        job_score = 0.0

        # Title match
        if title in AI_TITLES:
            job_score += 30
        elif any(kw in title for kw in ["ai", "ml", "machine learning", "nlp",
                                          "search", "ranking", "recommendation",
                                          "data scien", "retrieval"]):
            job_score += 20
        elif any(kw in title for kw in ["software", "backend", "data engineer",
                                          "platform", "infrastructure"]):
            job_score += 8

        # Description content
        retrieval_hits = len(RETRIEVAL_KW.findall(desc))
        prod_hits      = len(PRODUCTION_KW.findall(desc))
        job_score += min(25, retrieval_hits * 5)
        job_score += min(15, prod_hits * 3)

        # Industry bonus
        if industry in PRODUCT_INDUSTRIES:
            job_score += 10

        # Consulting penalty
        if any(firm in company for firm in CONSULTING_FIRMS):
            job_score *= 0.3

        # Recency weight: current job = 1.0, previous = 0.8, older = 0.6
        recency = 1.0 if (i == 0 or is_curr) else (0.8 if i == 1 else 0.6)

        # Duration weight: longer tenure = more credibility
        dur_weight = min(1.5, max(0.5, dur / 24))

        total_score += job_score * recency * dur_weight

    return _clamp(total_score / max(len(history), 1))


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 3: EXPERIENCE QUALITY  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

def _experience_quality(c: dict) -> float:
    yoe = c["profile"].get("years_of_experience", 0)
    # Exact roadmap spec:
    # 5-9yr = 100, 4 or 10 = 80, 3 or 11-12 = 60, <3 or >15 = 20
    if 5 <= yoe <= 9:
        return 100.0
    elif yoe == 4 or yoe == 10:
        return 80.0
    elif yoe == 3 or (11 <= yoe <= 12):
        return 60.0
    elif yoe > 12:
        return 20.0
    else:  # < 3
        return 20.0


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 4: INDUSTRY ALIGNMENT  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

INDUSTRY_SCORES = {
    "ai/ml": 100, "saas": 90, "fintech": 85, "edtech": 85,
    "adtech": 80, "e-commerce": 80, "healthtech": 80,
    "food delivery": 75, "insurance tech": 75,
    "transportation": 70, "media tech": 70, "gaming": 70,
    "software": 65, "technology": 60,
    "it services": 30, "manufacturing": 20,
    "paper products": 10, "conglomerate": 15, "consulting": 20,
}

def _industry_alignment(c: dict) -> float:
    history  = c.get("career_history", [])
    curr_ind = c["profile"].get("current_industry", "").lower()

    # Score current industry (weight 2x) + past industries
    scores = []
    if curr_ind:
        scores.append(INDUSTRY_SCORES.get(curr_ind, 30) * 2)

    for job in history[:3]:
        ind = job.get("industry", "").lower()
        if ind:
            scores.append(INDUSTRY_SCORES.get(ind, 30))

    if not scores:
        return 30.0
    return _clamp(sum(scores) / (len(scores) + 1))  # +1 to avoid over-weighting 1 job


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 5: SENIORITY SIGNALS  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

def _seniority_signals(c: dict) -> float:
    title = c["profile"].get("current_title", "").lower()
    yoe   = c["profile"].get("years_of_experience", 0)

    # JD wants someone who writes code — not pure manager/architect
    if any(kw in title for kw in ["vp", "director", "chief", "head of"]):
        return 20.0   # over-senior for this role

    if any(kw in title for kw in ["manager", "architect"]) and yoe > 10:
        return 35.0   # may not be hands-on anymore

    if any(kw in title for kw in ["senior", "staff", "principal", "lead"]):
        base = 85.0
    elif any(kw in title for kw in ["engineer", "scientist", "developer", "analyst"]):
        base = 75.0
    elif any(kw in title for kw in ["junior", "associate", "intern"]):
        base = 40.0
    else:
        base = 50.0

    # YoE alignment bonus
    if 5 <= yoe <= 9:
        base = min(100, base + 10)

    return _clamp(base)


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 6: EDUCATION QUALITY  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

TIER_SCORES = {"tier_1": 100, "tier_2": 80, "tier_3": 60, "tier_4": 40, "unknown": 50}
RELEVANT_DEGREES = {
    "computer science", "cs", "information technology", "it",
    "artificial intelligence", "machine learning", "data science",
    "mathematics", "statistics", "physics", "electrical engineering",
    "electronics", "software engineering",
}

def _education_quality(c: dict) -> float:
    education = c.get("education", [])
    if not education:
        return 50.0

    scores = []
    for edu in education:
        tier    = edu.get("tier", "unknown")
        degree  = edu.get("degree", "").lower()
        field   = edu.get("field_of_study", "").lower()
        t_score = TIER_SCORES.get(tier, 50)

        # Degree relevance bonus
        relevant = any(kw in field for kw in RELEVANT_DEGREES)
        if relevant:
            t_score = min(100, t_score + 15)

        # PhD bonus for research background
        if "ph.d" in degree or "phd" in degree:
            t_score = min(100, t_score + 10)

        scores.append(t_score)

    return _clamp(max(scores))   # take best education credential


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION 7: PLATFORM SIGNALS  (0-100)
# ══════════════════════════════════════════════════════════════════════════════

def _platform_signals(c: dict) -> float:
    sig = c["redrob_signals"]

    # Exact roadmap formula:
    # completeness×0.3 + rr×100×0.2 + icr×100×0.2 + saves(cap20)×2.5×0.15 + github(cap100)×0.15
    completeness = sig.get("profile_completeness_score", 0)        # 0-100
    rr           = sig.get("recruiter_response_rate", 0) * 100     # 0-100
    icr          = sig.get("interview_completion_rate", 0) * 100   # 0-100
    saves        = min(20, sig.get("saved_by_recruiters_30d", 0))  # cap 20
    github       = sig.get("github_activity_score", -1)
    github_val   = min(100, max(0, github)) if github >= 0 else 0  # cap 100, -1 → 0

    raw = (
        completeness * 0.3 +
        rr           * 0.2 +
        icr          * 0.2 +
        saves * 2.5  * 0.15 +
        github_val   * 0.15
    )
    return _clamp(raw)


# ══════════════════════════════════════════════════════════════════════════════
# NEGATIVE PENALTIES
# ══════════════════════════════════════════════════════════════════════════════

def _compute_penalties(c: dict) -> dict:
    history = c.get("career_history", [])
    sig     = c["redrob_signals"]
    skills  = c.get("skills", [])

    all_companies = [job.get("company", "").lower() for job in history]
    all_desc      = " ".join(job.get("description", "") for job in history)
    all_titles    = " ".join(job.get("title", "").lower() for job in history)
    skill_names   = " ".join(s["name"].lower() for s in skills)

    penalties = {}

    # 1. All consulting — multiply final score by 0.3
    is_all_consulting = all(
        any(firm in co for firm in CONSULTING_FIRMS)
        for co in all_companies if co
    )
    if is_all_consulting and len(all_companies) >= 2:
        penalties["all_consulting"] = 0.3

    # 2. Only LangChain/OpenAI wrapper — no pre-LLM era ML
    has_langchain = bool(ONLY_LANGCHAIN_KW.search(all_desc + skill_names))
    has_pre_llm   = bool(re.search(
        r"sklearn|scikit|pytorch|tensorflow|xgboost|spark|hadoop|"
        r"recommender|ranking|retrieval|search.system|faiss|elasticsearch",
        all_desc, re.I
    ))
    if has_langchain and not has_pre_llm:
        penalties["langchain_only"] = 0.4

    # 3. No production deployment evidence
    has_production = bool(PRODUCTION_KW.search(all_desc))
    if not has_production:
        penalties["no_production"] = 0.5

    # 4. CV/speech/robotics only — no NLP/IR
    has_cv_speech = bool(CV_SPEECH_KW.search(all_desc + skill_names))
    has_nlp_ir    = bool(re.search(
        r"nlp|natural.language|text|embedding|retrieval|ranking|search|"
        r"recommendation|transformer|bert|gpt",
        all_desc + skill_names, re.I
    ))
    if has_cv_speech and not has_nlp_ir:
        penalties["cv_speech_only"] = 0.4

    # 5. Title-chaser: avg tenure < 18 months across multiple roles
    if len(history) >= 3:
        avg_tenure = sum(j.get("duration_months", 12) for j in history) / len(history)
        if avg_tenure < 18:
            penalties["title_chaser"] = 0.6

    return penalties


def _compute_subtractions(c: dict) -> float:
    """Computes flat point deductions for notice period, inactivity, and low response rate."""
    sig      = c["redrob_signals"]
    subtract = 0.0

    # Notice period
    notice = sig.get("notice_period_days", 0)
    if notice > 60:
        subtract += 20

    # Inactivity
    inactive_days = _days_since(sig.get("last_active_date", "2020-01-01"))
    if inactive_days > 90:
        subtract += 15

    # Low response rate
    rr = sig.get("recruiter_response_rate", 1.0)
    if rr < 0.2:
        subtract += 20

    return subtract


# ══════════════════════════════════════════════════════════════════════════════
# DIMENSION WEIGHTS  (must sum to 1.0)
# ══════════════════════════════════════════════════════════════════════════════

WEIGHTS = {
    "skill_match":      0.25,
    "career_history":   0.25,
    "experience":       0.15,
    "industry":         0.10,
    "seniority":        0.10,
    "education":        0.05,
    "platform":         0.10,
}


# ══════════════════════════════════════════════════════════════════════════════
# MAIN SCORING FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def score_candidate(c: dict) -> dict:
    """Scores a single candidate across all 7 dimensions and returns individual scores, penalties, and final_rule_score."""
    scores = {
        "skill_match":    _skill_match(c),
        "career_history": _career_relevance(c),
        "experience":     _experience_quality(c),
        "industry":       _industry_alignment(c),
        "seniority":      _seniority_signals(c),
        "education":      _education_quality(c),
        "platform":       _platform_signals(c),
    }

    # Weighted sum
    weighted = sum(scores[dim] * WEIGHTS[dim] for dim in WEIGHTS)

    # Apply multiplicative penalties
    penalties = _compute_penalties(c)
    for _, mult in penalties.items():
        weighted *= mult

    # Apply subtractive penalties
    subtract = _compute_subtractions(c)
    final    = _clamp(weighted - subtract)

    return {
        "candidate_id":     c["candidate_id"],
        "final_rule_score": round(final, 4),
        "dimension_scores": {k: round(v, 2) for k, v in scores.items()},
        "penalties":        penalties,
        "subtracted":       round(subtract, 2),
        "weighted_before_penalties": round(weighted / (
            # reverse the multiply to show pre-penalty weighted score
            float(__import__('math').prod(p for p in penalties.values())) or 1
        ), 2),
    }


def score_all(candidates: list[dict], verbose: bool = True) -> list[dict]:
    """Scores all candidates and returns the list sorted by final_rule_score descending."""
    if verbose:
        print(f"Scoring {len(candidates):,} candidates ...")

    results = [score_candidate(c) for c in candidates]
    results.sort(key=lambda x: -x["final_rule_score"])

    if verbose:
        print(f"Done. Score range: {results[-1]['final_rule_score']:.2f} – "
              f"{results[0]['final_rule_score']:.2f}")

    return results
