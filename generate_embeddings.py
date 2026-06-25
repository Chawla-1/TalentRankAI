"""
Generates BGE-small-en-v1.5 embeddings for all candidates and the job description,
saving them to the data/ folder so the semantic ranker can load them instantly.
"""

import json
import os
import time

import numpy as np
from sentence_transformers import SentenceTransformer

_HERE           = os.path.dirname(os.path.abspath(__file__))
_DATA           = os.path.join(_HERE, "India_runs_data_and_ai_challenge")
CANDIDATES_PATH = os.path.join(_DATA, "candidates.jsonl")
DATA_DIR        = os.path.join(_HERE, "data")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "candidate_embeddings.npy")
IDS_PATH        = os.path.join(DATA_DIR, "candidate_ids.json")
JD_EMB_PATH     = os.path.join(DATA_DIR, "jd_embedding.npy")

os.makedirs(DATA_DIR, exist_ok=True)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 512   # larger batch = fewer prints, faster on 24-core

# BGE requires prefix on query side only, not on document side
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

JD_TEXT = (
    "Senior AI Engineer Founding Team Redrob AI Series A AI-native talent intelligence platform "
    "Pune Noida India Hybrid 5 to 9 years experience production engineering "
    "embeddings retrieval vector search semantic search dense retrieval sparse retrieval hybrid retrieval "
    "vector database Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS HNSW ANN "
    "Python production code code quality deployed to real users meaningful scale "
    "ranking systems learning to rank LTR NDCG MRR MAP offline evaluation online evaluation A/B test "
    "LLM fine-tuning LoRA QLoRA PEFT transformers RAG retrieval augmented generation "
    "recommendation systems recommender system search relevance candidate matching "
    "product company startup founding team ship deploy production system real users scale "
    "applied ML AI machine learning NLP natural language processing text embeddings "
    "6 to 8 years applied ML AI product company shipped ranking search recommendation "
    "Noida Pune Hyderabad Mumbai Delhi NCR Bangalore India willing to relocate"
)


def build_candidate_text(c: dict) -> str:
    """Builds a single text string per candidate that captures title, career, and skills for embedding."""
    p     = c["profile"]
    parts = []

    parts.append(p.get("headline", ""))
    parts.append(p.get("summary", "")[:400])
    parts.append(f"Current: {p.get('current_title','')} at {p.get('current_company','')}")

    for i, job in enumerate(c.get("career_history", [])[:5]):
        desc = job.get("description", "")[:350]
        txt  = f"{job.get('title','')} at {job.get('company','')} ({job.get('industry','')}). {desc}"
        # repeat recent jobs — more weight on current experience
        repeats = max(1, 3 - i)
        for _ in range(repeats):
            parts.append(txt)

    # Skills sorted by proficiency + duration
    prof_order = {"expert": 0, "advanced": 1, "intermediate": 2, "beginner": 3}
    skills_sorted = sorted(
        c.get("skills", []),
        key=lambda s: (prof_order.get(s.get("proficiency", "beginner"), 99),
                       -s.get("duration_months", 0))
    )[:15]
    for s in skills_sorted:
        parts.append(f"{s['name']} ({s.get('proficiency','')}, {s.get('duration_months',0)}mo)")

    combined = " ".join(p for p in parts if p)
    return combined[:2000]


def main():
    t0 = time.time()

    # Load candidates
    print("Loading candidates ...")
    candidates = []
    with open(CANDIDATES_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    n = len(candidates)
    print(f"Loaded {n:,} candidates  ({time.time()-t0:.1f}s)")

    # Build text
    print("Building candidate texts ...")
    cand_ids   = [c["candidate_id"] for c in candidates]
    cand_texts = [build_candidate_text(c) for c in candidates]
    avg_len    = sum(len(t) for t in cand_texts) / n
    print(f"Texts built  avg_len={avg_len:.0f} chars  ({time.time()-t0:.1f}s)")

    # Load model
    print(f"\nLoading model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)
    dim   = model.get_sentence_embedding_dimension()
    print(f"Model loaded  dim={dim}  ({time.time()-t0:.1f}s)")

    # Encode JD (with BGE query prefix)
    print("\n[JD] Starting JD embedding ...")
    jd_query     = BGE_QUERY_PREFIX + JD_TEXT
    jd_embedding = model.encode(
        [jd_query],
        batch_size=1,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    np.save(JD_EMB_PATH, jd_embedding)
    print(f"[JD] Done  shape={jd_embedding.shape}  saved to {JD_EMB_PATH}")

    # Encode candidates batch by batch with progress
    print(f"\n{'='*65}")
    print(f"Encoding {n:,} candidates  |  batch_size={BATCH_SIZE}")
    n_batches = (n + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"Total batches: {n_batches}")
    print(f"{'='*65}")

    all_embs = []
    for batch_idx in range(n_batches):
        start_i = batch_idx * BATCH_SIZE
        end_i   = min(start_i + BATCH_SIZE, n)
        batch   = cand_texts[start_i:end_i]

        elapsed   = time.time() - t0
        rate      = start_i / elapsed if elapsed > 0 else 0
        remaining = (n - start_i) / rate if rate > 0 else 999

        print(f"[Batch {batch_idx+1:>4}/{n_batches}]  "
              f"candidates {start_i+1:>7,} - {end_i:>7,}  "
              f"START  |  elapsed={elapsed/60:.1f}min  "
              f"remaining≈{remaining/60:.1f}min", flush=True)

        batch_embs = model.encode(
            batch,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        all_embs.append(batch_embs)

        elapsed = time.time() - t0
        print(f"[Batch {batch_idx+1:>4}/{n_batches}]  "
              f"candidates {start_i+1:>7,} - {end_i:>7,}  "
              f"DONE   |  elapsed={elapsed/60:.1f}min", flush=True)

    # Stack and save
    embeddings = np.vstack(all_embs).astype(np.float32)
    print(f"\n{'='*65}")
    print(f"All embeddings done  shape={embeddings.shape}  ({time.time()-t0:.1f}s)")

    np.save(EMBEDDINGS_PATH, embeddings)
    with open(IDS_PATH, "w") as f:
        json.dump(cand_ids, f)

    size_mb = os.path.getsize(EMBEDDINGS_PATH) / 1024 / 1024
    print(f"Saved: {EMBEDDINGS_PATH}  ({size_mb:.1f} MB)")
    print(f"Saved: {IDS_PATH}")

    # Sanity check — top 5 by similarity
    print("\nTop 5 candidates by cosine similarity to JD:")
    sims = (embeddings @ jd_embedding.T).flatten()
    top5 = np.argsort(sims)[-5:][::-1]
    for rank, idx in enumerate(top5, 1):
        c = candidates[idx]
        p = c["profile"]
        print(f"  #{rank}  {c['candidate_id']}  sim={sims[idx]:.4f}  "
              f"{p['current_title']} | {p['years_of_experience']}yr | {p['location']}")

    print(f"\nTotal time: {(time.time()-t0)/60:.1f} minutes")
    print("DONE.")


if __name__ == "__main__":
    main()
