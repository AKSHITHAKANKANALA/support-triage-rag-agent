"""
indexer.py
Builds a FAISS index over the support corpus in data/.
Run once, before main.py.

Usage:
    python indexer.py                       # uses default paths (../data, ./index)
    python indexer.py --data_dir ../data --index_dir ./index
"""
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from bs4 import BeautifulSoup


def detect_company(filepath: str) -> str:
    """Tag chunks by company based on path."""
    p = filepath.lower().replace("\\", "/")
    if "/hackerrank/" in p or p.endswith("/hackerrank") or "hackerrank" in Path(p).parts:
        return "HackerRank"
    if "/claude/" in p or "claude" in Path(p).parts or "/anthropic/" in p:
        return "Claude"
    if "/visa/" in p or "visa" in Path(p).parts:
        return "Visa"
    return "Unknown"


def read_doc(filepath: Path) -> str:
    try:
        text = filepath.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

    suffix = filepath.suffix.lower()
    if suffix in {".html", ".htm"} or "<html" in text[:200].lower():
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n")

    if suffix == ".json":
        try:
            data = json.loads(text)
            text = json.dumps(data, indent=2) if isinstance(data, (dict, list)) else str(data)
        except Exception:
            pass

    return text


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)] if words else []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(words):
            break
        start += chunk_size - overlap
    return chunks


def load_corpus(data_dir: Path) -> List[Dict]:
    records = []
    files = [f for f in data_dir.rglob("*")
             if f.is_file() and f.suffix.lower() in
             {".txt", ".md", ".html", ".htm", ".json"}]

    print(f"Found {len(files)} files in {data_dir}")
    for f in tqdm(files, desc="Loading docs"):
        text = read_doc(f)
        if not text.strip():
            continue
        company = detect_company(str(f))
        chunks = chunk_text(text)
        for i, c in enumerate(chunks):
            records.append({
                "text": c,
                "source": str(f.relative_to(data_dir)),
                "company": company,
                "chunk_id": i,
            })
    print(f"Created {len(records)} chunks")
    return records


def build_index(records: List[Dict], model_name: str = "all-MiniLM-L6-v2"):
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    texts = [r["text"] for r in records]
    print("Embedding chunks (this can take a few minutes)...")
    embs = model.encode(texts, batch_size=64, show_progress_bar=True,
                        convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)  # inner product = cosine on normalized vectors
    index.add(embs)
    print(f"Built FAISS index: {index.ntotal} vectors, dim={dim}")
    return index, model_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="../data")
    p.add_argument("--index_dir", type=str, default="./index")
    p.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    args = p.parse_args()

    data_dir = Path(args.data_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise SystemExit(f"data_dir does not exist: {data_dir}")

    records = load_corpus(data_dir)
    if not records:
        raise SystemExit("No docs found.")

    index, model_name = build_index(records, args.model)
    faiss.write_index(index, str(index_dir / "faiss.index"))
    with open(index_dir / "records.pkl", "wb") as f:
        pickle.dump(records, f)
    with open(index_dir / "meta.json", "w") as f:
        json.dump({"model": model_name, "n_chunks": len(records)}, f)
    print(f"Saved index to {index_dir}")


if __name__ == "__main__":
    main()
