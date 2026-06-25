# Redrob Candidate Ranking System

Submission for the **Intelligent Candidate Discovery & Ranking Challenge** by Redrob AI.

Ranks 100,000 candidates against a Senior AI Engineer JD using a 4-stage pipeline:
1. Hard filtering (availability, fit, honeypots) → 100K → ~12K
2. Rule-based scoring across 7 dimensions → scores 0–100
3. Semantic similarity using BGE-small-en-v1.5 embeddings
4. Blend (60% rule + 40% semantic) with engagement boosts → top 100

---

## How to reproduce

**Step 1 — Install dependencies:**
```
pip install -r requirements.txt
```

**Step 2 — Place the candidate dataset** (provided by organizers):
```
India_runs_data_and_ai_challenge/candidates.jsonl
```

**Step 3 — Compute honeypot risk scores** (generates `honeypot_candidates.jsonl`):
```
python honeypot_risk.py
```

**Step 4 — Generate embeddings** (one-time offline step, ~90 min on CPU — may exceed 5 min limit, but the ranking step in Step 5 runs in ~20 sec):
```
python generate_embeddings.py
```

**Step 5 — Run the ranker** (produces `submission.csv` in ~20 seconds):
```
python rank.py --candidates ./India_runs_data_and_ai_challenge/candidates.jsonl --out ./submission.csv
```

---

## File structure

```
rank.py                    Main entry point — runs the full 4-stage pipeline
generate_embeddings.py     Offline pre-computation of BGE-small-en-v1.5 embeddings
honeypot_risk.py           Builds the honeypot risk score list from 8 consistency signals
train_honeypot.py          Trains the Random Forest honeypot classifier (optional, offline)
requirements.txt           Python dependencies

src/
  filters.py              Stage 1 — availability, fit, and honeypot filters
  scorer.py               Stage 2 — 7-dimension rule-based scoring
  semantic_ranker.py      Stage 3 — cosine similarity with JD embedding
  blender.py              Stage 4 — score blend, boosts, diversity, final top-100
  reasoning_engine.py     Generates 1-line fact-grounded reasoning per candidate

data/
  candidate_embeddings.npy   BGE-small embeddings for all 100K candidates (tracked via Git LFS)
  candidate_ids.json         Ordering of candidate IDs matching the embeddings matrix
  jd_embedding.npy           Pre-computed JD embedding

models/
  honeypot_model.pkl         Trained Random Forest honeypot classifier
  honeypot_features.json     Feature names and importance metadata
```

---

## Compute environment
- Python 3.10, CPU only (no GPU used at ranking time)
- ~16 GB RAM
- Embedding pre-computation uses sentence-transformers with BGE-small-en-v1.5
- Ranking step runs in ~20 seconds on CPU
