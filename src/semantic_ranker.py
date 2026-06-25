"""
Stage 3 of the pipeline — loads pre-computed BGE-small candidate embeddings and computes
cosine similarity against the JD embedding to find the top-500 semantically closest candidates
in milliseconds, complementing the rule-based score from Stage 2.
"""

import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(_HERE, "data")
EMBEDDINGS_PATH = os.path.join(DATA_DIR, "candidate_embeddings.npy")
IDS_PATH        = os.path.join(DATA_DIR, "candidate_ids.json")
JD_EMB_PATH     = os.path.join(DATA_DIR, "jd_embedding.npy")


class SemanticRanker:
    """
    Loads pre-computed embeddings once and computes cosine similarity
    between the JD and any subset of candidates in milliseconds.
    """

    def __init__(
        self,
        embeddings_path: str = EMBEDDINGS_PATH,
        ids_path: str = IDS_PATH,
        jd_emb_path: str = JD_EMB_PATH,
    ):
        print("Loading embeddings ...")

        # Candidate embeddings: (100000, 384) float32
        self.embeddings = np.load(embeddings_path, mmap_mode="r")  # memory-mapped = fast load
        print(f"  candidate_embeddings: {self.embeddings.shape}  dtype={self.embeddings.dtype}")

        # Candidate ID order (must match embedding row order)
        with open(ids_path, "r") as f:
            self.all_ids = json.load(f)
        print(f"  candidate_ids: {len(self.all_ids):,}")

        # JD embedding: (1, 384) float32
        self.jd_embedding = np.load(jd_emb_path)
        print(f"  jd_embedding: {self.jd_embedding.shape}")

        # Build index: candidate_id → row position in embeddings matrix
        self.id_to_idx = {cid: i for i, cid in enumerate(self.all_ids)}

        print("Embeddings loaded.\n")

    def rank(
        self,
        candidate_ids: list[str],
        top_k: int = 500,
    ) -> list[dict]:
        """Given a list of survivor candidate IDs, returns top-k sorted by cosine similarity to the JD."""
        n = len(candidate_ids)
        if n == 0:
            return []

        # Map IDs to row indices — skip any not found in embeddings
        indices   = []
        valid_ids = []
        for cid in candidate_ids:
            idx = self.id_to_idx.get(cid)
            if idx is not None:
                indices.append(idx)
                valid_ids.append(cid)
            else:
                print(f"  [WARNING] {cid} not found in embeddings — skipped")

        if not indices:
            return []

        # Gather embedding rows for survivors
        # mmap_mode means this is a cheap slice, not a full copy
        cand_embs = self.embeddings[indices]   # shape: (n_survivors, 384)

        # Cosine similarity = dot product (embeddings are L2-normalised)
        # jd_embedding shape: (1, 384) → transpose to (384, 1)
        sims = cand_embs @ self.jd_embedding.T   # shape: (n_survivors, 1)
        sims = sims.flatten()                     # shape: (n_survivors,)

        # Top-k by similarity
        actual_k = min(top_k, len(sims))
        top_k_indices = np.argpartition(sims, -actual_k)[-actual_k:]
        top_k_indices = top_k_indices[np.argsort(sims[top_k_indices])[::-1]]

        results = [
            {
                "candidate_id":   valid_ids[i],
                "semantic_score": float(sims[i]),
            }
            for i in top_k_indices
        ]

        return results

    def get_similarity(self, candidate_id: str) -> float:
        """Return cosine similarity for a single candidate. Useful for debugging."""
        idx = self.id_to_idx.get(candidate_id)
        if idx is None:
            return 0.0
        emb = self.embeddings[idx:idx+1]   # (1, 384)
        return float((emb @ self.jd_embedding.T).flatten()[0])

    def get_similarity_batch(self, candidate_ids: list[str]) -> dict[str, float]:
        """Return {candidate_id: similarity} for a batch."""
        results = {}
        for cid in candidate_ids:
            results[cid] = self.get_similarity(cid)
        return results
