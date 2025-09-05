"""
Embeddings helpers for Moodio (CLIP-based).

- Loads a CLIP model and processor from Hugging Face.
- Provides `encode_image(pil_image)` and `encode_text(text)` returning L2-normalized numpy vectors.
"""

from typing import Optional
import numpy as np
from PIL import Image
import torch
from transformers import CLIPModel, AutoProcessor

_MODEL_NAME = "openai/clip-vit-base-patch32"

class ClipEmbedder:
    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(_MODEL_NAME).to(self.device)
        self.processor = AutoProcessor.from_pretrained(_MODEL_NAME)
        self.model.eval()

    @torch.inference_mode()
    def encode_image(self, pil_image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        image_embeds = self.model.get_image_features(**inputs)
        emb = torch.nn.functional.normalize(image_embeds, p=2, dim=-1)
        return emb.squeeze(0).detach().cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_text(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros(self.model.config.projection_dim, dtype=np.float32)
        inputs = self.processor(text=[text], return_tensors="pt", padding=True).to(self.device)
        text_embeds = self.model.get_text_features(**inputs)
        emb = torch.nn.functional.normalize(text_embeds, p=2, dim=-1)
        return emb.squeeze(0).detach().cpu().numpy().astype(np.float32)
