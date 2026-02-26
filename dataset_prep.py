"""
python /Users/nagamounicaganiUsa/Desktop/Capstone/codeBase/dataset_prep.py
python /Users/nagamounicaganiUsa/Desktop/Capstone/codeBase/dataset_prep.py query
python questionsCheck.py

conda create -n rag310 -c conda-forge python=3.10 "numpy<2" llvm-openmp -y
conda activate rag310
python -m pip install -U pip
python -m pip install requests beautifulsoup4 pandas tqdm pypdf numpy faiss-cpu
python -m pip install -U torch torchvision torchaudio
python -m pip install -U sentence-transformers transformers accelerate peft

conda activate rag310
python -m pip uninstall -y transformers accelerate peft sentence-transformers
python -m pip install "transformers==4.41.2" "accelerate==0.31.0" "peft==0.11.1" "sentence-transformers==3.0.1"

"""
import os
import re
import json
import hashlib
import argparse
from dataclasses import dataclass, asdict
from typing import List, Tuple
from urllib.parse import urlparse

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import requests
import pandas as pd
from bs4 import BeautifulSoup
from tqdm import tqdm
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import faiss
faiss.omp_set_num_threads(1)

# ----------------------------
# Config / Defaults
# ----------------------------
DEFAULT_OUT_DIR = "health_rag_data"
DEFAULT_CHUNK_SIZE_WORDS = 220
DEFAULT_CHUNK_OVERLAP_WORDS = 60
DEFAULT_EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 5


# ----------------------------
# Put your guideline URLs here (PDF or HTML)
# ----------------------------
def default_urls() -> List[str]:
    URLS =[
       "https://www.nice.org.uk/guidance/ng28",
       "https://www.nice.org.uk/guidance/ph38",
       "https://www.nice.org.uk/guidance/qs6" ,
       "https://medlineplus.gov/diabetestype2.html" ,
       "https://medlineplus.gov/diabetescomplications.html",
       "https://www.cdc.gov/diabetes/risk-factors/index.html",
       "https://www.cdc.gov/high-blood-pressure/about/index.html",
       "https://www.cdc.gov/high-blood-pressure/prevention/index.html",
       "https://www.cdc.gov/high-blood-pressure/living-with/index.html",
       "https://www.who.int/publications/i/item/who-ucn-ncd-20.1",
       "https://www.who.int/publications/i/item/9789240102248",
       "https://www.who.int/docs/default-source/ncds/diabetes-training-manual.pdf",
       "https://www.nice.org.uk/guidance/ng136",
       "https://www.nice.org.uk/guidance/qs28",
       " https://www.who.int/publications-detail-redirect/9789240050969",
       " https://iris.who.int/handle/10665/119810",
       "https://www.who.int/teams/noncommunicable-diseases/guidelines-for-hypertension",
       "https://www.cdc.gov/high-blood-pressure/about/index.html",
       "https://www.cdc.gov/high-blood-pressure/prevention/index.html",
       "https://www.cdc.gov/high-blood-pressure/living-with/index.html",
       "https://www.nice.org.uk/guidance/ng90",
       "https://medlineplus.gov/heartdiseases.html",
       "https://medlineplus.gov/cholesterollevelswhatyouneedtoknow.html",
       "https://www.nice.org.uk/guidance/cg181",
       "https://www.who.int/publications/i/item/9789240001367?utm_source=chatgpt.com",
       "https://iris.who.int/bitstream/handle/10665/333221/9789240001367-eng.pdf?utm_source=chatgpt.com",
       "https://www.cdc.gov/heart-disease/prevention/index.html" ,
       "https://www.cdc.gov/heart-disease/risk-factors/index.html"
       ]
    URLS = [u.strip() for u in URLS if u.strip()]
    return URLS


# ----------------------------
# Data structures
# ----------------------------
@dataclass
class DocChunk:
    chunk_id: str
    source_org: str
    source_url: str
    title: str
    section_hint: str
    text: str


# ----------------------------
# Utilities
# ----------------------------
def stable_id(*parts: str) -> str:
    h = hashlib.sha256("||".join(parts).encode("utf-8")).hexdigest()
    return h[:16]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def chunk_words(text: str, chunk_size: int, overlap: int) -> List[str]:
    words = (text or "").split()
    if len(words) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def guess_org(url: str) -> str:
    host = (urlparse(url).netloc or "").lower()
    if "who.int" in host:
        return "WHO"
    if "cdc.gov" in host:
        return "CDC"
    if "nice.org.uk" in host:
        return "NICE"
    if "medlineplus.gov" in host or "nih.gov" in host or "nlm.nih.gov" in host:
        return "NIH/NLM"
    if "ncbi.nlm.nih.gov" in host:
        return "PubMed/PMC"
    return "Other"


def ensure_dirs(out_dir: str) -> Tuple[str, str, str, str]:
    raw_dir = os.path.join(out_dir, "raw")
    pdf_dir = os.path.join(raw_dir, "pdf")
    html_dir = os.path.join(raw_dir, "html")
    artifacts_dir = os.path.join(out_dir, "artifacts")

    os.makedirs(pdf_dir, exist_ok=True)
    os.makedirs(html_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)
    return raw_dir, pdf_dir, html_dir, artifacts_dir


# ----------------------------
# Fetch / Extract
# ----------------------------
def download_file(url: str, out_path: str, timeout: int = 40) -> None:
    r = requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(out_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 256):
            if chunk:
                f.write(chunk)


def fetch_html(url: str, timeout: int = 40) -> str:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return r.text


def extract_text_from_pdf(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages: List[str] = []
    for p in reader.pages:
        pages.append(p.extract_text() or "")
    return clean_text("\n".join(pages))


def extract_text_from_html(html: str) -> Tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")

    # Remove common non-content blocks
    for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else "Untitled"

    main = soup.find("main")
    container = main if main else soup.body if soup.body else soup

    text = container.get_text(separator=" ", strip=True)
    return title, clean_text(text)


# ----------------------------
# Build chunks
# ----------------------------
def make_chunks_for_doc(
    source_url: str,
    title: str,
    full_text: str,
    chunk_size_words: int,
    chunk_overlap_words: int,
    section_hint: str = "",
) -> List[DocChunk]:
    source_org = guess_org(source_url)
    full_text = clean_text(full_text)

    chunks = chunk_words(full_text, chunk_size_words, chunk_overlap_words)
    out: List[DocChunk] = []
    for i, ch in enumerate(chunks):
        chunk_id = stable_id(source_url, str(i), ch[:80])
        out.append(
            DocChunk(
                chunk_id=chunk_id,
                source_org=source_org,
                source_url=source_url,
                title=title,
                section_hint=section_hint,
                text=ch,
            )
        )
    return out


# ----------------------------
# Embeddings + FAISS
# ----------------------------
def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    # cosine similarity via normalized vectors + inner product
    faiss.normalize_L2(embeddings)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_jsonl(path: str, records: List[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> List[dict]:
    meta: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                meta.append(json.loads(line))
    return meta


# ----------------------------
# Build pipeline
# ----------------------------
def build_artifacts(
    urls: List[str],
    out_dir: str,
    chunk_size_words: int,
    chunk_overlap_words: int,
    embed_model_name: str,
) -> None:
    _, pdf_dir, html_dir, artifacts_dir = ensure_dirs(out_dir)

    all_chunks: List[DocChunk] = []

    for url in tqdm(urls, desc="Fetching docs"):
        try:
            if url.lower().endswith(".pdf"):
                filename = stable_id(url) + ".pdf"
                pdf_path = os.path.join(pdf_dir, filename)

                if not os.path.exists(pdf_path):
                    download_file(url, pdf_path)

                text = extract_text_from_pdf(pdf_path)
                title = os.path.basename(pdf_path)  # fallback title
                all_chunks.extend(
                    make_chunks_for_doc(
                        source_url=url,
                        title=title,
                        full_text=text,
                        chunk_size_words=chunk_size_words,
                        chunk_overlap_words=chunk_overlap_words,
                    )
                )
            else:
                html = fetch_html(url)
                html_path = os.path.join(html_dir, stable_id(url) + ".html")

                if not os.path.exists(html_path):
                    with open(html_path, "w", encoding="utf-8") as f:
                        f.write(html)

                title, text = extract_text_from_html(html)
                all_chunks.extend(
                    make_chunks_for_doc(
                        source_url=url,
                        title=title,
                        full_text=text,
                        chunk_size_words=chunk_size_words,
                        chunk_overlap_words=chunk_overlap_words,
                    )
                )
        except Exception as e:
            print(f"[WARN] Failed URL: {url}\n  Error: {e}")

    if not all_chunks:
        raise RuntimeError("No chunks created. Provide valid PDF/HTML guideline URLs.")

    df = pd.DataFrame([asdict(c) for c in all_chunks])
    chunks_csv = os.path.join(artifacts_dir, "chunks.csv")
    df.to_csv(chunks_csv, index=False)
    print(f"Saved chunks: {chunks_csv} (rows={len(df)})")

    model = SentenceTransformer(embed_model_name)
    texts = df["text"].tolist()
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    index = build_faiss_index(emb)
    faiss_path = os.path.join(artifacts_dir, "faiss.index")
    faiss.write_index(index, faiss_path)

    meta_records = df.to_dict(orient="records")
    meta_path = os.path.join(artifacts_dir, "metadata.jsonl")
    save_jsonl(meta_path, meta_records)

    print(f"Saved FAISS index: {faiss_path}")
    print(f"Saved metadata: {meta_path}")
    print("Done. Run: python health_rag_onefile.py query")


# ----------------------------
# Query pipeline
# ----------------------------
def query_loop(out_dir: str, embed_model_name: str, top_k: int) -> None:
    artifacts_dir = os.path.join(out_dir, "artifacts")
    index_path = os.path.join(artifacts_dir, "faiss.index")
    meta_path = os.path.join(artifacts_dir, "metadata.jsonl")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Missing FAISS index: {index_path}. Run build first.")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Missing metadata: {meta_path}. Run build first.")

    index = faiss.read_index(index_path)
    metadata = load_jsonl(meta_path)
    model = SentenceTransformer(embed_model_name)

    print("\nInteractive query mode. Type 'exit' to quit.")
    while True:
        q = input("\nAsk a healthcare guideline question (or 'exit'): ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break

        q_emb = model.encode([q], convert_to_numpy=True).astype("float32")
        faiss.normalize_L2(q_emb)

        scores, ids = index.search(q_emb, top_k)

        print("\nTop evidence chunks:\n")
        for rank, (idx, score) in enumerate(zip(ids[0], scores[0]), start=1):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata[int(idx)]
            print(f"{rank}) score={float(score):.3f} | {item.get('source_org')} | {item.get('title')}")
            print(f"   url: {item.get('source_url')}")
            txt = item.get("text", "")
            print(f"   text: {txt[:300]}{'...' if len(txt) > 300 else ''}")
            print()


# ----------------------------
# CLI helpers
# ----------------------------
def read_urls_file(path: str) -> List[str]:
    urls: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            u = line.strip()
            if u and not u.startswith("#"):
                urls.append(u)
    return urls


def dedupe_keep_order(urls: List[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for u in urls:
        if u not in seen:
            out.append(u)
            seen.add(u)
    return out


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Single-file Health Guidelines RAG builder + query tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Download/extract/chunk/embed and build FAISS index")
    pb.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output directory (default: health_rag_data)")
    pb.add_argument("--url", action="append", default=[], help="Add a URL (repeatable)")
    pb.add_argument("--urls-file", default="", help="Text file with one URL per line")
    pb.add_argument("--chunk-size-words", type=int, default=DEFAULT_CHUNK_SIZE_WORDS)
    pb.add_argument("--chunk-overlap-words", type=int, default=DEFAULT_CHUNK_OVERLAP_WORDS)
    pb.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL_NAME)

    pq = sub.add_parser("query", help="Interactive query against built FAISS index")
    pq.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output directory used for build")
    pq.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL_NAME)
    pq.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)

    # In a Colab environment, sys.argv often contains unexpected arguments related to the kernel.
    # To avoid parsing these, we can explicitly pass an empty list for default execution,
    # or specific arguments for 'build'/'query' commands.
    # However, the `main` function is designed to handle this by accepting an `argv` parameter.
    return p.parse_args(argv)


# ----------------------------
# Main
# ----------------------------
def main(argv: List[str] = None) -> None:
    # If argv is None, argparse will use sys.argv (default command-line behavior)
    # If argv is an empty list [], argparse will not try to parse sys.argv
    # If argv is ['build'] or ['query'], argparse will parse these explicit args
    args = parse_args(argv)

    if args.cmd == "build":
        urls: List[str] = []

        if args.urls_file:
            urls.extend(read_urls_file(args.urls_file))
        if args.url:
            urls.extend(args.url)

        # If user didn't pass URLs, use the hardcoded list (your missing part)
        if not urls:
            urls = default_urls()

        urls = dedupe_keep_order(urls)

        if not urls:
            raise SystemExit("No URLs provided and default URLS list is empty.")

        build_artifacts(
            urls=urls,
            out_dir=args.out,
            chunk_size_words=args.chunk_size_words,
            chunk_overlap_words=args.chunk_overlap_words,
            embed_model_name=args.embed_model,
        )

    elif args.cmd == "query":
        query_loop(out_dir=args.out, embed_model_name=args.embed_model, top_k=args.top_k)


if __name__ == "__main__":
    # --- Colab Execution Control ---
    # To run 'build' mode, uncomment the following line:
    # main(argv=['build'])

    # To run 'query' mode, uncomment the following line (after building the index first):
    main(argv=['query'])

    # You can also pass other arguments like --out, --urls-file, etc.
    # For example, to build with a specific output directory:
    # main(argv=['build', '--out', 'my_custom_data'])
    # -------------------------------