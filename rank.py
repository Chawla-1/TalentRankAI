"""
This is the main entry point — it runs all 4 stages (filter → score → embed → blend)
and writes the final top-100 CSV, then validates the output format automatically.
"""

import argparse
import csv
import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

from src.filters          import apply_all_filters, load_honeypot_ids
from src.scorer           import score_all
from src.semantic_ranker  import SemanticRanker
from src.blender          import blend_and_rank
from src.reasoning_engine import generate_all_reasoning


def load_candidates(path: str) -> list[dict]:
    """Loads candidates from a .jsonl or .jsonl.gz file."""
    import gzip

    candidates = []
    opener = gzip.open if path.endswith(".gz") else open

    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                candidates.append(json.loads(line))
    return candidates


def run_pipeline(
    candidates_path: str,
    output_path: str,
    team_id: str = "team_submission",
    verbose: bool = True,
) -> list[dict]:
    """Runs the full 4-stage ranking pipeline and writes the submission CSV."""
    wall_start = time.time()

    # ── Load candidates ───────────────────────────────────────────────────────
    if verbose:
        print(f"\n{'='*60}")
        print(f"  Redrob Ranking Pipeline")
        print(f"{'='*60}")
        print(f"\nLoading candidates from: {candidates_path}")

    t0 = time.time()
    candidates = load_candidates(candidates_path)
    n_total = len(candidates)

    if verbose:
        print(f"Loaded {n_total:,} candidates  ({time.time()-t0:.1f}s)")

    # ── Load honeypot IDs ─────────────────────────────────────────────────────
    honeypot_path = os.path.join(_HERE, "honeypot_candidates.jsonl")
    honeypot_ids  = load_honeypot_ids(honeypot_path)
    if verbose:
        print(f"Honeypot IDs loaded: {len(honeypot_ids):,}")

    # ── Stage 1: Hard Filtering ───────────────────────────────────────────────
    if verbose:
        print(f"\n[Stage 1] Hard Filtering ...")
    t0 = time.time()
    survivors, filter_stats = apply_all_filters(
        candidates, honeypot_ids, verbose=verbose
    )
    t_stage1 = time.time() - t0
    if verbose:
        print(f"[Stage 1] Done in {t_stage1:.1f}s → {len(survivors):,} survivors")

    if len(survivors) < 100:
        print(f"[WARNING] Only {len(survivors)} survivors after filtering — "
              f"relaxing thresholds not implemented. Proceeding with available.")

    # ── Stage 2: Rule-Based Scoring ───────────────────────────────────────────
    if verbose:
        print(f"\n[Stage 2] Rule-Based Scoring {len(survivors):,} candidates ...")
    t0 = time.time()
    rule_scores = score_all(survivors, verbose=False)
    t_stage2 = time.time() - t0
    if verbose:
        print(f"[Stage 2] Done in {t_stage2:.1f}s  "
              f"range: {rule_scores[-1]['final_rule_score']:.1f} – "
              f"{rule_scores[0]['final_rule_score']:.1f}")

    # ── Stage 3: Semantic Similarity ──────────────────────────────────────────
    if verbose:
        print(f"\n[Stage 3] Semantic Similarity ...")
    t0 = time.time()
    ranker = SemanticRanker(
        embeddings_path=os.path.join(_HERE, "data", "candidate_embeddings.npy"),
        ids_path=os.path.join(_HERE, "data", "candidate_ids.json"),
        jd_emb_path=os.path.join(_HERE, "data", "jd_embedding.npy"),
    )
    survivor_ids     = [c["candidate_id"] for c in survivors]
    semantic_results = ranker.rank(survivor_ids, top_k=2000)
    t_stage3 = time.time() - t0
    if verbose:
        print(f"[Stage 3] Done in {t_stage3:.3f}s  "
              f"top-2000 semantic similarity computed")

    # ── Stage 4: Blend + Re-rank ──────────────────────────────────────────────
    if verbose:
        print(f"\n[Stage 4] Blending + Final Re-ranking ...")
    t0 = time.time()
    top100 = blend_and_rank(
        rule_scores,
        semantic_results,
        candidates,
        honeypot_ids=honeypot_ids,
        verbose=verbose,
    )
    t_stage4 = time.time() - t0
    if verbose:
        print(f"[Stage 4] Done in {t_stage4:.3f}s  "
              f"final score range: {top100[-1]['blend_score']:.1f} – "
              f"{top100[0]['blend_score']:.1f}")

    # ── Phase 4: Reasoning Generation ────────────────────────────────────────
    if verbose:
        print(f"\n[Phase 4] Generating reasoning for {len(top100)} candidates ...")
    t0 = time.time()
    reasoning_map = generate_all_reasoning(top100, candidates)
    t_reason = time.time() - t0
    if verbose:
        print(f"[Phase 4] Done in {t_reason:.3f}s")

    # ── Write submission CSV ──────────────────────────────────────────────────
    if verbose:
        print(f"\nWriting submission CSV → {output_path}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile, quoting=csv.QUOTE_ALL)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])

        for entry in top100:
            cid  = entry["candidate_id"]
            rank = entry["rank"]
            # Normalise blend score to 0-1 range for submission
            score = round(entry["blend_score"] / 100, 4)
            text  = reasoning_map.get(cid, "")
            writer.writerow([cid, rank, score, text])

    if verbose:
        print(f"Saved: {output_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_time = time.time() - wall_start
    if verbose:
        print(f"\n{'='*60}")
        print(f"  PIPELINE COMPLETE")
        print(f"{'='*60}")
        print(f"  Total runtime:    {total_time:.1f}s  ({total_time/60:.1f} min)")
        print(f"  Stage 1 filter:   {t_stage1:.1f}s")
        print(f"  Stage 2 scoring:  {t_stage2:.1f}s")
        print(f"  Stage 3 semantic: {t_stage3:.3f}s")
        print(f"  Stage 4 blend:    {t_stage4:.3f}s")
        print(f"  Reasoning:        {t_reason:.3f}s")
        print(f"\n  Input:     {n_total:,} candidates")
        print(f"  Survivors: {len(survivors):,} after Stage 1")
        print(f"  Output:    {len(top100)} ranked candidates in {output_path}")
        print(f"{'='*60}\n")

        # Print top 10 for quick sanity check
        cand_map = {c["candidate_id"]: c for c in candidates}
        print("Top 10 final ranking:")
        print(f"{'Rank':<5} {'ID':<14} {'Score':>6}  {'Title':<40} {'YoE':>5}")
        print("-"*70)
        for entry in top100[:10]:
            cid   = entry["candidate_id"]
            cand  = cand_map.get(cid)
            title = cand["profile"]["current_title"][:39] if cand else "?"
            yoe   = cand["profile"]["years_of_experience"] if cand else 0
            score = round(entry["blend_score"] / 100, 4)
            print(f"{entry['rank']:<5} {cid:<14} {score:>6.4f}  {title:<40} {yoe:>5.1f}")

    return top100


def validate_output(csv_path: str, candidates_path: str) -> bool:
    """Checks the submission CSV for correct headers, valid IDs, unique ranks, and non-increasing scores."""
    print(f"\nValidating {csv_path} ...")

    try:
        valid_ids = set()
        import gzip
        opener = gzip.open if candidates_path.endswith(".gz") else open
        with opener(candidates_path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    valid_ids.add(json.loads(line)["candidate_id"])

        errors = []
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header != ["candidate_id", "rank", "score", "reasoning"]:
                errors.append(f"Wrong header: {header}")

            rows       = []
            seen_ids   = set()
            seen_ranks = set()

            for i, row in enumerate(reader, 2):
                if len(row) != 4:
                    errors.append(f"Row {i}: expected 4 columns, got {len(row)}")
                    continue

                cid, rank_s, score_s, reasoning = row
                import re
                if not re.match(r"^CAND_[0-9]{7}$", cid):
                    errors.append(f"Row {i}: invalid candidate_id {cid!r}")
                if cid not in valid_ids:
                    errors.append(f"Row {i}: {cid} not in dataset")
                if cid in seen_ids:
                    errors.append(f"Row {i}: duplicate candidate_id {cid}")
                seen_ids.add(cid)

                try:
                    rank = int(rank_s)
                    if not 1 <= rank <= 100:
                        errors.append(f"Row {i}: rank {rank} out of range")
                    if rank in seen_ranks:
                        errors.append(f"Row {i}: duplicate rank {rank}")
                    seen_ranks.add(rank)
                except ValueError:
                    errors.append(f"Row {i}: invalid rank {rank_s!r}")
                    rank = None

                try:
                    score = float(score_s)
                except ValueError:
                    errors.append(f"Row {i}: invalid score {score_s!r}")
                    score = None

                rows.append((rank, score, cid))

        if len(rows) != 100:
            errors.append(f"Expected 100 data rows, got {len(rows)}")

        # Check non-increasing scores
        rows_sorted = sorted([r for r in rows if r[0] and r[1]], key=lambda x: x[0])
        for i in range(len(rows_sorted) - 1):
            r1, s1, _ = rows_sorted[i]
            r2, s2, _ = rows_sorted[i+1]
            if s1 < s2:
                errors.append(f"Score not non-increasing: rank {r1}={s1} < rank {r2}={s2}")

        if errors:
            print(f"  VALIDATION FAILED ({len(errors)} errors):")
            for e in errors[:10]:
                print(f"    - {e}")
            return False
        else:
            print(f"  ✅ Validation PASSED — submission is valid")
            return True

    except Exception as ex:
        print(f"  Validation error: {ex}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Redrob Candidate Ranking System"
    )
    parser.add_argument(
        "--candidates",
        default=os.path.join(
            _HERE, "India_runs_data_and_ai_challenge", "candidates.jsonl"
        ),
        help="Path to candidates.jsonl or candidates.jsonl.gz",
    )
    parser.add_argument(
        "--out",
        default=os.path.join(_HERE, "submission.csv"),
        help="Output CSV path",
    )
    parser.add_argument(
        "--team-id",
        default="team_submission",
        help="Team ID (used for filename)",
    )
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip post-run validation",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Minimal output",
    )
    args = parser.parse_args()

    # Auto-name output using team ID if default
    out_path = args.out
    if out_path == os.path.join(_HERE, "submission.csv") and args.team_id != "team_submission":
        out_path = os.path.join(_HERE, f"{args.team_id}.csv")

    # Run pipeline
    top100 = run_pipeline(
        candidates_path=args.candidates,
        output_path=out_path,
        team_id=args.team_id,
        verbose=not args.quiet,
    )

    # Validate
    if not args.no_validate:
        validate_output(out_path, args.candidates)

    return 0


if __name__ == "__main__":
    sys.exit(main())
