# 🎶 Moodio: AI-Powered Song Recommender

<img width="1378" height="762" alt="Screenshot 2025-09-09 at 7 56 56 AM" src="https://github.com/user-attachments/assets/50bbc4a3-48fd-421f-aedc-a33522dfdef9" />


Upload a **photo** + add a short **vibe prompt** → get a song recommendation.  
Moodio uses **CLIP embeddings** to understand the “mood” of an image and matches it with songs from a curated dataset (currently ~500 Pop & Hip-Hop tracks).

Think of it as your **AI DJ for Instagram and TikTok vibes**.  

---

## 🚀 Features
- 📸 Upload a photo (selfie, landscape, outfit, etc.)
- ✍️ Add a short text vibe prompt (e.g., *“summer beach vibes”*, *“gym hype”*, *“chill late-night”*)
- 🎧 Returns a matching **song recommendation** with artist + tags
- ⚡ Powered by:
  - [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) (vision + text embeddings)
  - [FAISS](https://github.com/facebookresearch/faiss) (vector similarity search)
  - [Gradio](https://www.gradio.app/) (fast web UI for ML apps)

---

## 📂 Project Structure
MOODIO/
├── app.py                 # Main Gradio app
├── scripts/
│   └── build_index.py     # Builds FAISS index from songs.csv
├── services/
│   └── embeddings.py      # CLIP embedder service
├── data/
│   ├── songs.csv          # 500+ songs with tags
│   └── song_index.faiss   # Vector index (auto-generated)
├── requirements.txt       # Python dependencies
└── README.md              # This file

---

## ▶️ Quickstart

Clone repo and install dependencies:
```bash
git clone [https://github.com/stefenewers/moodiov1.git
cd moodio
pip install -r requirements.txt
```

Build the FAISS index (only needed if you update `songs.csv`):
```bash
python scripts/build_index.py
```

Run the app:
```bash
python app.py
```

You’ll get a Gradio link like:
```
Running on public URL: https://xxxx.gradio.live
```

Open it in your browser → upload a photo → enter a prompt → get a song 🎶

---

## 📊 Dataset
- **500+ songs** (Pop & Hip-Hop focus)
- Each song includes:
  - Title
  - Artist
  - Genre
  - Vibe tags (e.g., *hype;night drive;uplifting*)
  - Fake preview URLs (for now; can be replaced with Spotify API later)

---

## 🌱 Future Roadmap
- 🔗 Integrate with **Spotify API** for real audio previews
- 🎶 Expand genres (EDM, Rock, Afrobeats, Dancehall…)
- 👤 User personalization (favorites, history, custom playlists)
- ☁️ Deploy on **Hugging Face Spaces** or **Streamlit Cloud**

---

## 👨‍💻 Author
Built with ❤️ by Stefen Ewers (https://github.com/stefenewers)
Masters student in AI/ML • Passionate about **music + machine learning**
