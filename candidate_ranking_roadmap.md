# Intelligent Candidate Discovery & Ranking System — Full Technical Roadmap

## Executive Summary

**Goal:** Rank 100,000 candidates and shortlist the top 100 for a **Senior AI Engineer — Founding Team** role at Redrob AI.

**Core Constraints:**
- Runtime: **5 minutes**
- Memory: **16 GB**
- Compute: **CPU only** (no GPU, no network during ranking)
- Output: CSV with top 100 candidates ranked best-fit first, plus 1-2 sentence reasoning per candidate
- **Honeypot trap:** >10% honeypots in top 100 → automatic disqualification
- **Anti-trap:** Keyword matching alone will fail; the dataset is explicitly designed to punish keyword stuffing

**Philosophy (from the JD itself):**
> "The right answer involves reasoning about the gap between what the JD says and what the JD means. A Tier 5 candidate may not use the words 'RAG' or 'Pinecone' in their profile, but if their career history shows they built a recommendation system at a product company, they're a fit."

---

## Phase 0: Understand the JD Deeply

Before writing any code, extract **explicit requirements**, **implicit signals**, and **disqualifiers** from the JD.

### 0.1 Explicit Must-Haves (Hard Filters)

| Requirement | How to Detect in Data |
|-------------|----------------------|
| Production experience with embeddings-based retrieval | Career history description mentions "embedding", "retrieval", "vector search", "semantic search", "similarity search", or related synonyms. Look for evidence in `career_history[].description` and `skills[].name`. |
| Production experience with vector DBs / hybrid search | Career history mentions Pinecone, Weaviate, Qdrant, Milvus, OpenSearch, Elasticsearch, FAISS, or similar. |
| Strong Python | `skills[].name` contains "Python" with proficiency >= advanced, or career history explicitly mentions Python engineering. |
| Ranking evaluation frameworks | Mentions of NDCG, MRR, MAP, A/B testing, offline benchmarks, ranking evaluation in career history or skills. |
| Notice period | `redrob_signals.notice_period_days` <= 30 preferred; <= 60 acceptable with higher bar. >90 is a strong negative signal. |
| Location | `profile.location` in Pune, Noida, Delhi NCR, Mumbai, Hyderabad, Bangalore (Tier-1 Indian cities). `redrob_signals.willing_to_relocate` = true helps for non-local candidates. |
| Experience | `profile.years_of_experience` ideally 5-9, but 4-10 acceptable if other signals are strong. <3 or >15 need extraordinary evidence. |

### 0.2 Nice-to-Haves (Soft Boosts)

| Signal | Detection |
|--------|-----------|
| LLM fine-tuning (LoRA, QLoRA, PEFT) | Career history or skills mentions these terms. |
| Learning-to-rank (XGBoost, neural LTR) | Career history or skills. |
| HR-tech / recruiting tech / marketplace products | `profile.current_industry` or `career_history[].industry` in HR-tech, staffing, recruiting, marketplace. |
| Distributed systems / large-scale inference | Career history mentions scale, throughput, latency optimization, distributed serving. |
| Open-source contributions | `redrob_signals.github_activity_score` > 50, or career history mentions open-source. |

### 0.3 Explicit Disqualifiers (Hard Penalties / Auto-Reject)

> **Critical:** These are the "traps" the JD explicitly warns about. A candidate with perfect keyword alignment but any of these profiles should be down-ranked heavily.

| Disqualifier | Detection Logic |
|--------------|-----------------|
| Pure research only (no production deployment) | Career history contains only academic institutions, no product company, no "shipped", "deployed", "production" language. |
| Recent (<12 months) AI experience is only LangChain + OpenAI API calls | `career_history[].description` mentions only LangChain/LlamaIndex/OpenAI API with no pre-2023 ML experience. |
| Hasn't written production code in 18+ months | Most recent role is "Architect", "Tech Lead", "Manager" with no hands-on coding evidence. |
| Title-chaser (1.5-year job hops) | Average tenure in `career_history` < 18 months across multiple roles. |
| Only consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, Capgemini) | **All** companies in `career_history` are from this set. Note: currently at one + prior product company = fine. |
| Primary expertise is CV, speech, or robotics (no NLP/IR) | `skills[]` and `career_history` dominated by computer vision, speech, robotics keywords with minimal NLP/IR. |
| Closed-source only for 5+ years with no external validation | No papers, talks, open-source, blog posts — all work at proprietary companies with zero public signal. |

### 0.4 Behavioral Signals (Availability & Engagement)

> "A perfect-on-paper candidate who hasn't logged in for 6 months and has a 5% recruiter response rate is, for hiring purposes, not actually available."

| Signal | Field | Interpretation |
|--------|-------|----------------|
| Recently active | `redrob_signals.last_active_date` | Within last 30 days = strong positive. >180 days = strong negative. |
| Open to work | `redrob_signals.open_to_work_flag` | Must be true for serious consideration. |
| Recruiter response rate | `redrob_signals.recruiter_response_rate` | >0.5 = good. <0.2 = red flag. |
| Profile views (30d) | `redrob_signals.profile_views_received_30d` | Some activity is good. Zero = maybe stale. |
| Saved by recruiters (30d) | `redrob_signals.saved_by_recruiters_30d` | >0 is a strong positive signal of market demand. |
| Interview completion rate | `redrob_signals.interview_completion_rate` | >0.7 = reliable. <0.5 = flaky. |
| Offer acceptance rate | `redrob_signals.offer_acceptance_rate` | >0.5 = likely to accept. -1 (no history) = neutral. <0.3 = might reject. |
| Avg response time (hours) | `redrob_signals.avg_response_time_hours` | <24 = very engaged. >72 = slow. |
| Notice period | `redrob_signals.notice_period_days` | <=30 = ideal. 31-60 = acceptable. >90 = severely penalized. |

---

## Phase 1: Data Ingestion & EDA (Offline, Pre-Competition)

### 1.1 Load & Validate
```python
import gzip, json

# Load candidates
with gzip.open("candidates.jsonl.gz", "rt", encoding="utf-8") as f:
    candidates = [json.loads(line) for line in f if line.strip()]

assert len(candidates) == 100_000

# Validate schema compliance
# Check required fields, enum values, date formats
```

### 1.2 Exploratory Data Analysis (Critical for Trap Detection)

**You must understand the data distribution to spot honeypots.**

1. **Histograms & Distributions:**
   - `years_of_experience` distribution
   - `notice_period_days` distribution (look for impossible values)
   - `profile_completeness_score` distribution
   - `career_history` length distribution
   - `skills` count per candidate

2. **Anomaly Detection (Honeypot Hunting):**
   - Candidates with `notice_period_days` = 0 but `current_title` is senior → possible honeypot
   - `years_of_experience` inconsistent with `career_history` duration sum
   - `end_year` in education > `start_year` + expected duration
   - `skill_assessment_scores` with perfect 100s on dozens of unrelated skills
   - `profile_completeness_score` = 100 but minimal content → data fabrication
   - `recruiter_response_rate` = 1.0, `interview_completion_rate` = 1.0, `offer_acceptance_rate` = 1.0 — too perfect
   - Multiple candidates with identical or near-identical career histories (behavioral twins)
   - `github_activity_score` = -1 (no GitHub) but claims open-source contributions

3. **Text Analysis:**
   - Most common skills (TF-IDF across all candidates)
   - Most common job titles
   - Industry distribution
   - Location distribution

4. **Correlation Matrix:**
   - Which signals correlate with `saved_by_recruiters_30d`? (This is a proxy for "quality" in the platform.)

### 1.3 Build a Honeypot Classifier (Pre-Trained, Used at Runtime)

Since you can't train at runtime (5 min limit), train a lightweight honeypot detector **offline**:

**Features for Honeypot Detection:**
- Statistical anomalies: `notice_period_days` vs `years_of_experience`, `career_history` total months vs claimed YoE
- Text quality: readability score (Flesch-Kincaid) of `summary`, entropy of `career_history[].description`
- Signal perfection: count of signals that are exactly 0, 1, or -1 vs. realistic distributions
- Duplication: min hash or simhash of career history text to find near-duplicates
- Skill mismatch: `skills[].name` contains advanced ML terms but `career_history` is in unrelated industries

**Model:** A simple Random Forest or XGBoost classifier trained on synthetic honeypots and real candidates (if you can identify real ones via consistency checks).

**Output:** A `honeypot_score` per candidate (0 = likely real, 1 = likely fake). At runtime, any candidate with `honeypot_score > 0.7` is automatically excluded from the top 100.

---

## Phase 2: JD Feature Engineering (Pre-Computed)

### 2.1 Extract JD Keywords & Concepts

Don't just extract keywords. Extract **concepts** and **synonyms**.

**Tier 1 — Core Must-Haves (Highest Weight):**
- "embeddings", "embedding", "vector search", "semantic search", "dense retrieval", "sparse retrieval", "hybrid retrieval"
- "vector database", "vector store", "Pinecone", "Weaviate", "Qdrant", "Milvus", "OpenSearch", "Elasticsearch", "FAISS", "Annoy", "HNSW"
- "Python", "production code", "production system"
- "ranking", "ranker", "retrieval", "recommendation system", "recommender system"
- "NDCG", "MRR", "MAP", "evaluation framework", "offline evaluation", "online evaluation", "A/B test"

**Tier 2 — Nice-to-Haves (Medium Weight):**
- "LoRA", "QLoRA", "PEFT", "fine-tuning", "LLM fine-tuning"
- "learning to rank", "LTR", "XGBoost", "gradient boosting"
- "distributed systems", "inference optimization", "latency", "throughput"
- "HR tech", "recruiting tech", "talent marketplace", "staffing"

**Tier 3 — Context / Culture Fit (Low Weight but Differentiator):**
- "startup", "founding team", "early stage", "Series A", "product company"
- "ship", "shipping", "deploy", "deployment"
- "open source", "GitHub", "blog", "talk", "paper"
- "async", "write", "writing", "documentation"

**Negative Keywords (Penalties):**
- "LangChain" (if recent and only skill), "LlamaIndex" (if only skill)
- "TCS", "Infosys", "Wipro", "Accenture", "Cognizant", "Capgemini" (if *all* companies are from this set)
- "computer vision", "CV", "speech recognition", "robotics", "ROS" (if no NLP/IR evidence)
- "research only", "academic", "PhD" (if no production evidence)
- "architect", "tech lead" (if no recent hands-on coding)

### 2.2 Build Semantic Representations (Offline)

Since you have CPU-only and 5 minutes, **pre-compute embeddings** for:
1. Every candidate's `profile.summary`
2. Every candidate's concatenated `career_history[].description`
3. Every candidate's concatenated `skills[].name`
4. The full JD text

**Model choice:** Use a small, fast sentence-transformer model pre-downloaded:
- `all-MiniLM-L6-v2` (speed) or `BAAI/bge-small-en-v1.5` (quality/speed tradeoff)
- These are ~22-33M parameters, fast on CPU, and good for semantic similarity

**Storage:** Save as a `.npy` or `.parquet` file. At runtime, just load and compute cosine similarity.

---

## Phase 3: Multi-Stage Ranking Pipeline (Runtime Architecture)

The 5-minute, 16GB, CPU-only constraint demands a **funnel architecture**: cheap filters first, expensive models last.

### Stage 1: Hard Filtering (Target: 100K → ~20K, ~10 seconds)

Apply disqualifiers that are cheap to compute and eliminate clearly unfit candidates:

1. **Availability Filter:**
   - `open_to_work_flag` must be true
   - `last_active_date` within last 90 days (configurable)
   - `recruiter_response_rate` >= 0.1 (not completely unresponsive)

2. **Basic Fit Filter:**
   - `years_of_experience` between 3 and 12 (wider than JD's 5-9 to avoid false negatives)
   - `notice_period_days` <= 90 (severely penalize >60, but don't auto-filter if other signals are extraordinary)
   - `profile.country` = "India" or `willing_to_relocate` = true
   - `profile.location` in Tier-1 cities OR `willing_to_relocate` = true

3. **Honeypot Pre-Filter:**
   - Load pre-trained honeypot classifier
   - Exclude candidates with `honeypot_score > 0.7`

> **Note:** If this filters too aggressively and you drop below 100 candidates, relax the thresholds. The goal is top 100, not perfect filtering.

### Stage 2: Keyword & Rule-Based Scoring (Target: ~20K → ~2K, ~30 seconds)

Score remaining candidates on structured signals. Use vectorized pandas/numpy operations for speed.

**Scoring Dimensions (each 0-100, weighted sum):**

| Dimension | Weight | Calculation |
|-----------|--------|-------------|
| **Skill Match** | 25% | Count of Tier 1 skills present × proficiency weight (expert=1.0, advanced=0.8, intermediate=0.5, beginner=0.2) + Count of Tier 2 skills × 0.5. Penalize for negative-only skill profiles. |
| **Career History Relevance** | 25% | For each job in `career_history`, score title + description for JD keyword matches. Weight recent jobs higher. Weight product companies higher than services companies. |
| **Experience Quality** | 15% | `years_of_experience` in 5-9 range = 100. 4 or 10 = 80. 3 or 11-12 = 60. <3 or >15 = 20. |
| **Industry Alignment** | 10% | Current or past industry in AI/ML, SaaS, marketplace, HR-tech = high score. |
| **Seniority Signals** | 10% | Current title contains "Senior", "Staff", "Principal", "Lead", "Founding" = positive. "Manager" without technical keywords = mixed. "Intern", "Associate", "Junior" = negative. |
| **Education Quality** | 5% | `tier` in education: tier_1 = 100, tier_2 = 80, tier_3 = 60, tier_4 = 40. Degree relevance (CS, AI, ML, Data Science, Math, Physics = high). |
| **Platform Signals** | 10% | Composite: `profile_completeness_score` × 0.3 + `recruiter_response_rate` × 100 × 0.2 + `interview_completion_rate` × 100 × 0.2 + `saved_by_recruiters_30d` (capped at 20) × 2.5 × 0.15 + `github_activity_score` (capped at 100) × 0.15. |

**Negative Penalties (applied after positive score):**
- All consulting firms: multiply final score by 0.3
- Only LangChain/OpenAI in last 12 months: multiply by 0.4
- No production deployment evidence: multiply by 0.5
- Computer vision/speech only with no NLP: multiply by 0.4
- Title-chaser (avg tenure < 18 months): multiply by 0.6
- `notice_period_days` > 60: subtract 20 points
- `last_active_date` > 90 days: subtract 15 points
- `recruiter_response_rate` < 0.2: subtract 20 points

### Stage 3: Semantic Similarity (Target: ~2K → ~500, ~60 seconds)

Load pre-computed embeddings and compute cosine similarity with JD embedding:

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load pre-computed embeddings (n_candidates x 384 for MiniLM)
embeddings = np.load("candidate_embeddings.npy")  # shape: (100000, 384)
jd_embedding = np.load("jd_embedding.npy")  # shape: (1, 384)

# Filter to Stage 2 survivors
filtered_embeddings = embeddings[stage2_mask]

# Compute similarity
similarities = cosine_similarity(filtered_embeddings, jd_embedding).flatten()

# Top 500 by similarity
semantic_top500 = np.argsort(similarities)[-500:]
```

**Why this works:** The JD is written in plain, non-buzzword English. A candidate whose `summary` and `career_history` semantically aligns with concepts like "ship a working ranker" and "embedding drift" will score high even if they don't use the exact keywords. This catches the "Tier 5 candidates who don't say RAG but built a recommendation system" that the JD explicitly mentions.

### Stage 4: Final Re-Ranking & Blend (Target: ~500 → 100, ~30 seconds)

Combine Stage 2 rule-based score with Stage 3 semantic similarity into a final score:

```python
final_score = 0.6 * normalized_rule_score + 0.4 * semantic_similarity
```

Then apply **manual overrides / sanity checks** on the top 150:

1. **Recency Boost:** Candidates with `last_active_date` in last 30 days get +5 points.
2. **Response Rate Boost:** `recruiter_response_rate` > 0.8 and `avg_response_time_hours` < 24 get +5 points.
3. **Open Source Boost:** `github_activity_score` > 50 and career mentions open-source → +5 points.
4. **Honeypot Final Check:** Run the honeypot classifier on top 150. If any have `honeypot_score > 0.6`, drop them and replace with next candidate.
5. **Diversity Check:** Ensure top 100 isn't dominated by candidates from the same company or with identical profiles. If duplicates exist, keep the best one and diversify.

Select top 100 by final score.

---

## Phase 4: Reasoning Generation (1-2 Sentences per Candidate)

For each of the top 100, generate a concise justification. Since you can't call an LLM API at runtime (no network), use **template-based generation** with extracted evidence:

**Template Engine:**
```python
def generate_reasoning(candidate, scores):
    reasons = []
    
    # Evidence-based reasoning
    if scores["skill_match"] > 80:
        top_skills = [s["name"] for s in candidate["skills"] if s["proficiency"] in ["advanced", "expert"]]
        reasons.append(f"Strong skill match in {', '.join(top_skills[:3])}.")
    
    if scores["career_relevance"] > 80:
        recent_title = candidate["career_history"][0]["title"]
        recent_company = candidate["career_history"][0]["company"]
        reasons.append(f"Recent role at {recent_company} as {recent_title} aligns with AI/ML engineering needs.")
    
    if candidate["redrob_signals"]["notice_period_days"] <= 30:
        reasons.append(f"Available in {candidate['redrob_signals']['notice_period_days']} days.")
    elif candidate["redrob_signals"]["notice_period_days"] <= 60:
        reasons.append(f"Available in {candidate['redrob_signals']['notice_period_days']} days (acceptable notice period).")
    
    if candidate["redrob_signals"]["open_to_work_flag"]:
        reasons.append("Actively open to work.")
    
    if candidate["redrob_signals"]["saved_by_recruiters_30d"] > 5:
        reasons.append(f"High recruiter interest ({candidate['redrob_signals']['saved_by_recruiters_30d']} saves in 30d).")
    
    # Combine into 1-2 sentences
    reasoning = " ".join(reasons[:2])
    return reasoning
```

**Why templates?** They're deterministic, fast (<1 ms per candidate), and don't require network access. The evaluation rewards evidence-based reasoning, not poetic language.

---

## Phase 5: Output Formatting & Validation

### 5.1 CSV Output Format

```csv
rank,candidate_id,reasoning
1,CAND_0123456,"Strong skill match in Python, embeddings, and vector search. Recent role at Flipkart as Senior ML Engineer aligns with AI/ML engineering needs. Available in 15 days."
2,CAND_0987654,"...
```

### 5.2 Validation (Run Before Submitting)

- Exactly 100 rows
- `rank` is 1-100 with no duplicates
- `candidate_id` matches regex `^CAND_[0-9]{7}$`
- `reasoning` is 1-2 sentences (20-300 characters)
- All candidate_ids exist in the original dataset
- Honeypot rate check: run honeypot classifier on top 100; ensure < 10% flagged
- No duplicate candidate_ids

---

## Phase 6: Offline Training & Pre-Computation (Before Competition Day)

### 6.1 What to Pre-Compute

| Asset | How | Storage |
|-------|-----|---------|
| Candidate embeddings | `sentence-transformers` on CPU, batch processing | `embeddings.npy` (~100K × 384 × 4 bytes = ~150 MB) |
| JD embedding | Same model | `jd_embedding.npy` (~1.5 KB) |
| Honeypot classifier | Scikit-learn RandomForest/XGBoost, trained on synthetic + real data | `honeypot_model.pkl` (~5 MB) |
| Keyword dictionaries | Manual curation + TF-IDF extraction from corpus | `keywords.json` (~50 KB) |
| Company tier mapping | Manual mapping of common Indian companies to services/product/research tiers | `company_tiers.json` |

### 6.2 Honeypot Classifier Training (Detailed)

**Synthetic Honeypot Generation:**
Create synthetic honeypots by:
1. Taking real candidates and perturbing them to be inconsistent (e.g., `notice_period_days` = 0 but `years_of_experience` = 10)
2. Generating candidates with perfect scores across all metrics but shallow text
3. Creating near-duplicate profiles with slightly different IDs
4. Stuffing unrelated Tier 1 skills into a non-technical career history

**Real Labeling:**
Use consistency checks to label likely-real candidates:
- Career history durations sum to approximately `years_of_experience` × 12
- Text descriptions have reasonable entropy and readability
- Signals have realistic distributions (not all 0s or all 1s)
- Education end years are consistent with start years

**Model:**
```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Features: ~30 numerical features capturing consistency, distribution, text quality
X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2)
model = RandomForestClassifier(n_estimators=100, max_depth=10, n_jobs=-1)
model.fit(X_train, y_train)

# Save
import joblib
joblib.dump(model, "honeypot_model.pkl")
```

### 6.3 Submission Metadata

Prepare `submission_metadata.yaml` with:
- Team name, members
- GitHub repo link
- Sandbox link (HuggingFace Spaces / Streamlit Cloud / Colab / Replit / Docker / Binder)
- AI tools declaration (honest)
- Methodology summary (2-3 paragraphs)

---

## Phase 7: Sandbox / Hosted Environment

The competition requires a working sandbox. Build a minimal Streamlit app or FastAPI endpoint that:

1. Accepts a sample of candidates (JSONL or JSON)
2. Runs the pre-built pipeline (Stages 1-4)
3. Returns the top N candidates with reasoning

**Example Streamlit App Structure:**
```python
import streamlit as st
import json, gzip
from ranker import CandidateRanker  # Your pre-built ranker class

st.title("Redrob Candidate Ranker")

uploaded = st.file_uploader("Upload candidates.jsonl.gz", type="gz")
if uploaded:
    ranker = CandidateRanker(
        embeddings_path="embeddings.npy",
        honeypot_model_path="honeypot_model.pkl",
        keywords_path="keywords.json"
    )
    candidates = ranker.load_candidates(uploaded)
    top_100 = ranker.rank(candidates, top_n=100)
    st.write(top_100)
```

**Deployment:** HuggingFace Spaces (free, supports Streamlit) or Streamlit Cloud.

---

## Phase 8: Performance Budgeting (The 5-Minute Constraint)

| Phase | Time Budget | Memory Budget |
|-------|-------------|---------------|
| Load 100K candidates | 30 sec | ~2 GB |
| Load pre-computed embeddings | 10 sec | ~150 MB |
| Stage 1: Hard filtering | 10 sec | Negligible |
| Stage 2: Rule-based scoring | 30 sec | Negligible |
| Stage 3: Semantic similarity | 60 sec | ~50 MB for 2K vectors |
| Stage 4: Re-ranking & blend | 30 sec | Negligible |
| Reasoning generation | 10 sec | Negligible |
| Validation & output | 10 sec | Negligible |
| **Total** | **~3.5 minutes** | **~2.2 GB** |

**Headroom:** ~1.5 minutes for unexpected overhead, I/O, and garbage collection.

**Optimization Tips:**
- Use `pandas` with vectorized operations, not Python loops
- Use `numpy` for embedding math
- Use `joblib` for parallel processing where possible (but watch CPU contention)
- Avoid loading full text into memory if not needed after filtering
- Pre-compile regex patterns
- Use `orjson` or `ujson` for faster JSON parsing if needed

---

## Phase 9: Evaluation & Iteration Strategy

Since there is **no live leaderboard**, you must self-evaluate rigorously.

### 9.1 Offline Evaluation Metrics

1. **Top-K Diversity:**
   - How many unique companies in top 100? (Should be >30)
   - How many unique job titles? (Should be >20)
   - Average tenure of top 100? (Should be >24 months to avoid title-chasers)

2. **Honeypot Detection Rate:**
   - Run your honeypot classifier on top 100
   - Target: <5% flagged (gives margin below 10% disqualification threshold)

3. **JD Alignment Check:**
   - Manual spot-check of 10-20 candidates from top 100
   - Ask: "Would Redrob actually interview this person?"
   - Check for false positives (keyword stuffers who don't have real experience)
   - Check for false negatives (great candidates who got filtered out)

4. **Signal Distribution Check:**
   - `notice_period_days` histogram of top 100 (should skew low)
   - `years_of_experience` histogram (should peak around 5-9)
   - `recruiter_response_rate` histogram (should skew high)

### 9.2 A/B Testing Your Own Ranker

Create multiple variants and compare:
- **Variant A:** High weight on semantic similarity (0.6 semantic, 0.4 rules)
- **Variant B:** High weight on rule-based (0.4 semantic, 0.6 rules)
- **Variant C:** Different experience threshold (4-10 vs 5-9)
- **Variant D:** With/without honeypot classifier

Manually inspect top 20 of each variant. Which produces the most "interviewable" candidates?

### 9.3 Submission Strategy

- **Submission 1:** Your best conservative model (low honeypot risk, high JD alignment)
- **Submission 2:** A more aggressive variant if you have confidence
- **Submission 3:** Emergency fallback (never use unless first two have issues)

---

## Phase 10: Defensible Architecture (For Interview Stage)

Top submissions will be interviewed. Be ready to defend:

1. **Why your filtering thresholds?** "We chose 3-12 years instead of 5-9 because the JD explicitly says it's a range, not a requirement, and we didn't want to miss strong candidates at 4 or 10 years."

2. **Why your semantic model?** "We used `all-MiniLM-L6-v2` because it balances quality and CPU speed. At 100K candidates, a larger model would blow the 5-minute budget."

3. **How do you detect honeypots?** "We trained a Random Forest on consistency features — YoE vs. career duration, signal perfection, text entropy, and near-duplicate detection. We excluded any candidate with >70% honeypot probability."

4. **Why not just keyword matching?** "The JD explicitly says keyword matching is a trap. We use semantic similarity to catch candidates who express the same concepts in different words — e.g., someone who 'built a recommendation system' rather than saying 'embeddings'."

5. **How do you handle behavioral signals?** "We down-weight candidates who are inactive or unresponsive. A perfect profile is useless if the candidate won't reply."

6. **What would you do with more compute/time?** "Fine-tune a domain-specific bi-encoder on JD-candidate pairs, add a cross-encoder for final re-ranking, and use a more sophisticated learning-to-rank model like LambdaMART."

---

## Appendix A: File Structure

```
redrob-ranker/
├── data/
│   ├── candidates.jsonl.gz          # Input (provided)
│   ├── embeddings.npy              # Pre-computed candidate embeddings
│   └── jd_embedding.npy              # Pre-computed JD embedding
├── models/
│   └── honeypot_model.pkl          # Pre-trained honeypot classifier
├── config/
│   ├── keywords.json               # Tiered keyword lists
│   └── company_tiers.json          # Company classification
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Fast JSONL loading & validation
│   ├── filters.py                  # Stage 1 hard filters
│   ├── scorer.py                   # Stage 2 rule-based scoring
│   ├── semantic_ranker.py          # Stage 3 cosine similarity
│   ├── blender.py                  # Stage 4 final re-ranking
│   ├── honeypot_detector.py      # Honeypot classification
│   ├── reasoning_engine.py         # Template-based reasoning
│   └── validator.py                # Output validation
├── ranker.py                       # Main orchestrator
├── generate_embeddings.py          # Offline: compute embeddings
├── train_honeypot.py               # Offline: train honeypot detector
├── sandbox/
│   ├── app.py                      # Streamlit app
│   └── requirements.txt
├── tests/
│   └── test_ranker.py              # Unit tests
├── submission_metadata.yaml        # Competition metadata
└── README.md
```

## Appendix B: Key Libraries & Versions

```
python==3.11
numpy==1.26
pandas==2.1
scikit-learn==1.4
sentence-transformers==2.5
scipy==1.12
joblib==1.3
orjson==3.9       # Optional, faster JSON
streamlit==1.31  # For sandbox
```

## Appendix C: Checklist Before Submitting

- [ ] Ranker runs in <5 minutes on a 16GB CPU machine
- [ ] Output CSV has exactly 100 rows
- [ ] Ranks are 1-100 with no duplicates or gaps
- [ ] All candidate_ids exist in the input dataset
- [ ] Reasoning is 1-2 sentences per candidate
- [ ] Honeypot rate in top 100 is <5% (target), definitely <10%
- [ ] Top 100 contains >30 unique companies
- [ ] Top 100 contains >20 unique job titles
- [ ] No candidate appears twice
- [ ] Sandbox is live and functional
- [ ] GitHub repo is public and documented
- [ ] submission_metadata.yaml is complete and accurate
- [ ] AI tools are declared honestly
- [ ] Manual spot-check of top 20 looks reasonable

---

*This roadmap is designed for the Redrob Intelligent Candidate Discovery & Ranking Challenge. It prioritizes correctness, trap avoidance, and defensibility over complexity.*
