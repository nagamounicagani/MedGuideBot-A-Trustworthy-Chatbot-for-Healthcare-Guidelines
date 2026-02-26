"""
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
python questionsCheck.py

"""

import os
import json
import csv
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer



OUT_DIR = "health_rag_data"  # change if you used a different --out
ARTIFACTS_DIR = os.path.join(OUT_DIR, "artifacts")
INDEX_PATH = os.path.join(ARTIFACTS_DIR, "faiss.index")
META_PATH = os.path.join(ARTIFACTS_DIR, "metadata.jsonl")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5

TEST_QUESTIONS = [
    # Type 2 diabetes
    "What is first-line management for type 2 diabetes?",
    "What lifestyle changes are recommended for type 2 diabetes?",
    "What are common complications of type 2 diabetes?",

    # Hypertension
    "How is hypertension diagnosed?",
    "What is recommended first-line treatment for hypertension?",
    "What lifestyle changes reduce high blood pressure?",

    # Cardiovascular risk
    "How is cardiovascular risk assessed?",
    "What is lipid modification for cardiovascular disease prevention?",
    "What lifestyle interventions reduce cardiovascular risk?",
]


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_l2(v: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    return v / norm


def retrieve(
    query: str,
    model: SentenceTransformer,
    index: faiss.Index,
    metadata: List[Dict[str, Any]],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    q_emb = model.encode([query], convert_to_numpy=True).astype("float32")
    q_emb = normalize_l2(q_emb)  # cosine similarity via inner product

    scores, ids = index.search(q_emb, top_k)
    out = []
    for score, idx in zip(scores[0].tolist(), ids[0].tolist()):
        if idx < 0:
            continue
        m = metadata[int(idx)]
        out.append({
            "score": float(score),
            "source_org": m.get("source_org", "Unknown"),
            "title": m.get("title", "Untitled"),
            "section_hint": m.get("section_hint", ""),
            "source_url": m.get("source_url", ""),
            "text_snippet": (m.get("text", "")[:350] + ("..." if len(m.get("text", "")) > 350 else "")),
        })
    return out


def main():
    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError(f"Missing index at: {INDEX_PATH}. Run build first.")
    if not os.path.exists(META_PATH):
        raise FileNotFoundError(f"Missing metadata at: {META_PATH}. Run build first.")

    index = faiss.read_index(INDEX_PATH)
    metadata = load_jsonl(META_PATH)
    model = SentenceTransformer(EMBED_MODEL)

    # Output CSV for manual review
    out_csv = os.path.join(ARTIFACTS_DIR, "retrieval_sanity_check.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "question",
                "rank",
                "score",
                "source_org",
                "title",
                "section_hint",
                "source_url",
                "text_snippet",
                "manual_relevant"  # you fill: yes/no
            ]
        )
        writer.writeheader()

        for q in TEST_QUESTIONS:
            results = retrieve(q, model, index, metadata, top_k=TOP_K)

            print("\n" + "=" * 90)
            print("Q:", q)
            print("=" * 90)

            for rnk, r in enumerate(results, start=1):
                print(f"\n#{rnk} score={r['score']:.3f} | {r['source_org']} | {r['title']}")
                if r["section_hint"]:
                    print("   section:", r["section_hint"])
                print("   url:", r["source_url"])
                print("   snippet:", r["text_snippet"])

                writer.writerow({
                    "question": q,
                    "rank": rnk,
                    "score": r["score"],
                    "source_org": r["source_org"],
                    "title": r["title"],
                    "section_hint": r["section_hint"],
                    "source_url": r["source_url"],
                    "text_snippet": r["text_snippet"],
                    "manual_relevant": ""  # fill later
                })

    print(f"\nSaved retrieval sanity results to: {out_csv}")
    print("Open the CSV and fill 'manual_relevant' as yes/no for each row.")


if __name__ == "__main__":
    main()
