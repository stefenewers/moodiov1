"""
Builds the FAISS index from data/songs.csv.
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import faiss
from services.embeddings import ClipEmbedder

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_PATH = DATA_DIR / "songs.csv"
INDEX_PATH = DATA_DIR / "song_index.faiss"
META_PATH = DATA_DIR / "songs_meta.json"

def make_descriptor(row) -> str:
    parts = [f"{row['title']} by {row['artist']}"]
    if isinstance(row.get('tags', ''), str) and row['tags'].strip():
        parts.append(row['tags'])
    if isinstance(row.get('genre', ''), str) and row['genre'].strip():
        parts.append(f"genre: {row['genre']}")
    return ". ".join(parts)

def main():
    df = pd.read_csv(CSV_PATH)
    embedder = ClipEmbedder()

    descs = [make_descriptor(r) for _, r in df.iterrows()]
    vecs = [embedder.encode_text(d) for d in descs]
    X = np.vstack(vecs).astype(np.float32)

    dim = X.shape[1]
    index = faiss.IndexFlatIP(dim)  # cosine similarity since vectors are normalized
    index.add(X)
    faiss.write_index(index, str(INDEX_PATH))

    meta = []
    for _, r in df.iterrows():
        meta.append({
            "track_id": str(r.get("track_id")),
            "title": r.get("title"),
            "artist": r.get("artist"),
            "tags": r.get("tags", ""),
            "genre": r.get("genre", ""),
            "preview_url": r.get("preview_url", ""),
            "artwork_url": r.get("artwork_url", ""),
        })
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Wrote index → {INDEX_PATH}")
    print(f"Wrote metadata → {META_PATH}")

if __name__ == "__main__":
    main()
