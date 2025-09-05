# ===== Moodio MVP =====
# Upload a photo + optional prompt → 3 Pop/Hip-Hop song recommendations.
# Works with: gradio==3.50.2, fastapi==0.95.2, starlette==0.27.0, pydantic==1.10.13, anyio==3.7.1

# --- MUST be first (before importing gradio) ---
import os
os.environ["GRADIO_ANALYTICS_ENABLED"] = "false"

# --- Standard imports ---
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image
import gradio as gr

# --- Project paths / ensure we can import our modules ---
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# --- Local services ---
from services.embeddings import ClipEmbedder

# --- Optional FAISS (we fall back to NumPy if not available) ---
try:
    import faiss  # type: ignore
    HAVE_FAISS = True
except Exception:
    HAVE_FAISS = False

# --- Data locations ---
DATA_DIR   = ROOT / "data"
CSV_PATH   = DATA_DIR / "songs.csv"
INDEX_PATH = DATA_DIR / "song_index.faiss"
META_PATH  = DATA_DIR / "songs_meta.json"

# --- Build the FAISS index if it's missing (uses scripts/build_index.py) ---
def _auto_build_index_if_needed():
    # If there's no CSV, we can't build anything.
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"[Moodio] Missing CSV at {CSV_PATH}. Create data/songs.csv first."
        )
    # Build if either the FAISS file or the metadata file is missing.
    if (not META_PATH.exists()) or (not INDEX_PATH.exists()):
        print("[Moodio] Index not found. Building from data/songs.csv ...")
        from scripts.build_index import main as build_index_main
        build_index_main()
        print("[Moodio] Build complete.")

# Try to build on startup
_auto_build_index_if_needed()

# --- Load catalog metadata (list of dicts with title/artist/tags/preview/genre) ---
with open(META_PATH, "r", encoding="utf-8") as f:
    META = json.load(f)

# --- Load FAISS index if available ---
INDEX = None
if HAVE_FAISS and INDEX_PATH.exists():
    try:
        INDEX = faiss.read_index(str(INDEX_PATH))
        print("[Moodio] FAISS index loaded.")
    except Exception as e:
        print(f"[Moodio] Could not load FAISS index ({e}). Using NumPy fallback.")
        INDEX = None
else:
    print("[Moodio] FAISS not available or index missing. Using NumPy fallback.")

# --- Embedding model (CLIP) ---
EMBEDDER = ClipEmbedder()

# --- Vector helpers ---
def _normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)

def _cosine_sim(a, B):
    # a: (d,), B: (n, d)
    a = _normalize(a.astype(np.float32))
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    return Bn @ a

# Cache catalog text vectors for NumPy fallback
_CATALOG_VECS = None
def _ensure_catalog_vecs(embedder):
    global _CATALOG_VECS
    if _CATALOG_VECS is None:
        def make_desc(c):
            parts = [f"{c['title']} by {c['artist']}"]
            if c.get("tags"):  parts.append(c["tags"])
            if c.get("genre"): parts.append(f"genre: {c['genre']}")
            return ". ".join(parts)
        descs = [make_desc(c) for c in META]
        vecs  = [embedder.encode_text(t) for t in descs]
        _CATALOG_VECS = np.vstack(vecs).astype(np.float32)
    return _CATALOG_VECS

def _format_row(rank, sim, c, prompt):
    title = f"#{rank} {c['title']} — {c['artist']}"
    bits = []
    if prompt and str(prompt).strip():
        bits.append(f"matches prompt: {str(prompt).strip()}")
    if c.get("genre"): bits.append(c["genre"])
    if c.get("tags"):
        tags = [t.strip() for t in str(c['tags']).split(';') if t.strip()]
        if tags:
            bits.append(", ".join(tags[:3]))
    bits.append(f"similarity {float(sim):.2f}")
    why = " • ".join(bits)
    preview = c.get('preview_url') or ''
    return f"""
    <div style="margin-bottom:10px">
      <b>{title}</b><br/>
      {why}<br/>
      <a href="{preview}" target="_blank">Preview</a>
    </div>
    """

# --- Main recommender (returns EXACTLY THREE HTML strings) ---
def recommend(image, prompt, alpha=0.4):
    if image is None:
        return "<i>Please upload an image.</i>", "", ""

    # Encode the inputs
    v_img = EMBEDDER.encode_image(image)
    v_txt = EMBEDDER.encode_text(prompt) if prompt else None

    # Blend image & text
    if v_txt is None or not np.any(v_txt):
        q = v_img
    else:
        q = (1 - float(alpha)) * v_img + float(alpha) * v_txt
    q = _normalize(q)

    # Search
    if INDEX is not None:
        sims, idxs = INDEX.search(q.reshape(1, -1).astype(np.float32), 3)
        sims = sims.flatten()
        idxs = idxs.flatten()
    else:
        V = _ensure_catalog_vecs(EMBEDDER)
        sims_all = _cosine_sim(q, V)
        idxs = np.argsort(-sims_all)[:3]
        sims = sims_all[idxs]

    # Build 3 HTML outputs
    out = ["", "", ""]
    for i, (sim, idx) in enumerate(zip(sims, idxs)):
        c = META[int(idx)]
        out[i] = _format_row(i + 1, float(sim), c, prompt or "")
    return out[0], out[1], out[2]

# --- Gradio UI ---
with gr.Blocks(title="Moodio — Image → Song") as demo:
    gr.Markdown("# Moodio v0.1 (Pop / Hip-Hop)\nUpload a photo and an optional prompt. We'll blend image + text to recommend songs.")

    with gr.Row():
        with gr.Column():
            image  = gr.Image(label="Upload photo", type="pil")
            prompt = gr.Textbox(label="Prompt (optional)", placeholder="e.g., neon night, summer party, confident")
            alpha  = gr.Slider(minimum=0.0, maximum=0.8, value=0.4, step=0.05, label="Prompt influence (α)")
            submit = gr.Button("Recommend")
        with gr.Column():
            out1 = gr.HTML()
            out2 = gr.HTML()
            out3 = gr.HTML()

    submit.click(fn=recommend, inputs=[image, prompt, alpha], outputs=[out1, out2, out3])

# --- Launch ---
if __name__ == "__main__":
    # Use a public link so you don't rely on localhost
    demo.launch(share=True)
