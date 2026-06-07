"""
retriever.py
Loads the FAISS index and provides company-filtered semantic search.
"""
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import faiss
from sentence_transformers import SentenceTransformer


class Retriever:
    def __init__(self, index_dir: str = "./index"):
        index_dir = Path(index_dir)
        if not index_dir.exists():
            raise FileNotFoundError(
                f"Index dir not found: {index_dir}. Run indexer.py first."
            )
        self.index = faiss.read_index(str(index_dir / "faiss.index"))
        with open(index_dir / "records.pkl", "rb") as f:
            self.records: List[Dict] = pickle.load(f)
        with open(index_dir / "meta.json") as f:
            meta = json.load(f)
        self.model = SentenceTransformer(meta["model"])

    def search(self, query: str, k: int = 5,
               company: Optional[str] = None) -> List[Dict]:
        emb = self.model.encode([query], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
        fetch_k = k * 5 if company else k
        scores, idxs = self.index.search(emb, fetch_k)

        results = []
        for score, i in zip(scores[0], idxs[0]):
            if i < 0 or i >= len(self.records):
                continue
            r = dict(self.records[i])
            r["score"] = float(score)
            if company and r["company"] != company:
                continue
            results.append(r)
            if len(results) >= k:
                break
        return results
