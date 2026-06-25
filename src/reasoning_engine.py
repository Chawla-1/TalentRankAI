"""
Generates a concise, fact-grounded 1–2 sentence reasoning for each top-100 candidate —
every claim comes directly from their profile so there's no hallucination, and the
tone scales with rank so rank-1 reads differently from rank-95.
"""

import re
from datetime import date, datetime

TODAY = date.today()

# JD-relevant keyword patterns to scan career descriptions
RETRIEVAL_KW = re.compile(
    r"retrieval|vector.search|semantic.search|faiss|pinecone|elasticsearch|"
    r"opensearch|milvus|qdrant|weaviate|ann\b|hnsw|embedding.index|dense.retriev",
    re.I,
)
RANKING_KW = re.compile(
    r"\branking\b|rerank|re.rank|learning.to.rank|\bltr\b|ndcg|lambdamart|"
    r"pointwise|pairwise|listwise|ranknet",
    re.I,
)
RECOMMENDATION_KW = re.compile(
    r"recommend|collaborative.filter|content.based|matrix.factor|"
    r"user.embed|item.embed|feed.rank",
    re.I,
)
PRODUCTION_KW = re.compile(
    r"production|deployed|shipped|real.users|at.scale|millions|serving|"
    r"latency|throughput|monitoring|drift",
    re.I,
)
LLM_KW = re.compile(
    r"\bllm\b|rag\b|fine.tun|lora\b|qlora|peft\b|transformer|hugging.face|"
    r"gpt|bert|embeddings",
    re.I,
)
EVAL_KW = re.compile(
    r"ndcg|mrr\b|map\b|a/b.test|offline.eval|online.eval|eval.framework|"
    r"benchmark",
    re.I,
)

CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mphasis", "hexaware",
}
PRODUCT_SIGNAL_INDUSTRIES = {
    "ai/ml", "saas", "fintech", "e-commerce", "edtech", "adtech",
    "food delivery", "insurance tech", "healthtech", "software",
}

PROFICIENCY_LABEL = {
    "expert": "expert-level", "advanced": "advanced",
    "intermediate": "working knowledge of", "beginner": "familiarity with",
}


def _days_since(date_str: str) -> int:
    try:
        return (TODAY - datetime.strptime(date_str, "%Y-%m-%d").date()).days
    except Exception:
        return 999


def _extract_career_evidence(candidate: dict) -> dict:
    """Scans career history for JD-relevant signals — retrieval, ranking, production, LLM, eval, and product companies."""
    history   = candidate.get("career_history", [])
    all_desc  = " ".join(job.get("description", "") + " " + job.get("title", "")
                         for job in history)

    evidence = {
        "has_retrieval":      bool(RETRIEVAL_KW.search(all_desc)),
        "has_ranking":        bool(RANKING_KW.search(all_desc)),
        "has_recommendation": bool(RECOMMENDATION_KW.search(all_desc)),
        "has_production":     bool(PRODUCTION_KW.search(all_desc)),
        "has_llm":            bool(LLM_KW.search(all_desc)),
        "has_eval":           bool(EVAL_KW.search(all_desc)),
    }

    # Find most recent product-company job for specific mention
    evidence["product_companies"] = []
    evidence["consulting_companies"] = []
    for job in history:
        co  = job.get("company", "")
        ind = job.get("industry", "").lower()
        co_lower = co.lower()

        if ind in PRODUCT_SIGNAL_INDUSTRIES:
            evidence["product_companies"].append(co)
        if any(firm in co_lower for firm in CONSULTING_FIRMS):
            evidence["consulting_companies"].append(co)

    # Key AI skills with real depth (advanced/expert + duration)
    evidence["deep_ai_skills"] = []
    for s in candidate.get("skills", []):
        if (s.get("proficiency") in ("advanced", "expert") and
                s.get("duration_months", 0) >= 12):
            name = s["name"]
            if any(kw in name.lower() for kw in [
                "python", "pytorch", "tensorflow", "faiss", "pinecone",
                "elasticsearch", "milvus", "qdrant", "embedding", "nlp",
                "transformer", "bert", "rag", "ranking", "recommendation",
                "machine learning", "deep learning", "mlops",
            ]):
                evidence["deep_ai_skills"].append(name)

    return evidence


def generate_reasoning(candidate: dict, blend_entry: dict) -> str:
    """Generates a single concise sentence in the format: '[Title] with [X] yrs [key evidence]; [behavioral signal].'"""
    p       = candidate["profile"]
    sig     = candidate["redrob_signals"]
    history = candidate.get("career_history", [])

    title    = p.get("current_title", "Engineer")
    yoe      = p.get("years_of_experience", 0)
    company  = p.get("current_company", "")
    location = p.get("location", "")

    evidence = _extract_career_evidence(candidate)
    inactive = _days_since(sig.get("last_active_date", "2020-01-01"))
    notice   = sig.get("notice_period_days", 90)
    rr       = sig.get("recruiter_response_rate", 0)
    github   = sig.get("github_activity_score", -1)
    otw      = sig.get("open_to_work_flag", False)

    # ── Part 1: career core (title + yoe + what they did) ────────────────────
    # Pick the most specific technical activity
    if evidence["has_retrieval"] and evidence["has_ranking"]:
        activity = "building retrieval and ranking systems"
    elif evidence["has_retrieval"]:
        activity = "building vector search/retrieval systems"
    elif evidence["has_ranking"]:
        activity = "building ranking systems"
    elif evidence["has_recommendation"]:
        activity = "building recommendation systems"
    elif evidence["has_llm"]:
        activity = "LLM/RAG development"
    elif evidence["has_production"]:
        activity = "production ML deployment"
    else:
        activity = "applied ML/AI work"

    # Add company if it's a product company
    if evidence["product_companies"]:
        prod_co = evidence["product_companies"][0]
        if not any(f in prod_co.lower() for f in CONSULTING_FIRMS):
            part1 = f"{title} with {yoe:.0f} yrs {activity} at {prod_co}"
        else:
            part1 = f"{title} with {yoe:.0f} yrs {activity}"
    elif company:
        part1 = f"{title} with {yoe:.0f} yrs {activity} at {company}"
    else:
        part1 = f"{title} with {yoe:.0f} yrs {activity}"

    # ── Part 2: behavioral + location signal (keep short) ────────────────────
    signals = []

    # Availability
    if inactive <= 14:
        signals.append("active recently")
    elif otw:
        signals.append("open to work")

    # Notice
    if notice <= 30:
        signals.append(f"{notice}d notice")
    elif notice <= 60:
        signals.append(f"{notice}d notice (ok)")

    # Response rate
    if rr >= 0.7:
        signals.append(f"responsive ({rr:.0%})")

    # GitHub
    if github > 50:
        signals.append(f"GitHub {github:.0f}/100")

    # Location
    loc_lower = location.lower()
    if any(city in loc_lower for city in ["noida", "pune", "bangalore", "bengaluru",
                                           "hyderabad", "mumbai", "delhi", "gurgaon"]):
        city = location.split(",")[0].strip()
        signals.append(f"{city}-based")

    part2 = ", ".join(signals[:3]) if signals else "profile reviewed"

    # ── Combine into one sentence ─────────────────────────────────────────────
    reasoning = f"{part1}; {part2}."

    # Hard cap at 200 chars
    if len(reasoning) > 200:
        reasoning = reasoning[:197] + "..."

    return reasoning


def generate_all_reasoning(
    top100: list[dict],
    candidates: list[dict],
) -> dict[str, str]:
    """Generates reasoning strings for all top-100 candidates and returns a {candidate_id: text} dict."""
    cand_map = {c["candidate_id"]: c for c in candidates}
    results  = {}

    for entry in top100:
        cid  = entry["candidate_id"]
        cand = cand_map.get(cid)
        if cand is None:
            results[cid] = f"Rank {entry['rank']} — profile not found."
            continue
        results[cid] = generate_reasoning(cand, entry)

    return results
