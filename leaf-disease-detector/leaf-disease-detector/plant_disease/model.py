"""Model loading and prediction."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .disease_info import DiseaseInfo, get_disease_info

# MobileNetV2 fine-tuned on the PlantVillage dataset (38 classes, ~95% accuracy).
HF_MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODEL_DIR = PROJECT_ROOT / "model"


def resolve_model_source() -> str:
    """Priority: PLANT_MODEL env var > local ./model folder > Hugging Face Hub."""
    env = os.environ.get("PLANT_MODEL")
    if env:
        return env
    if (LOCAL_MODEL_DIR / "config.json").exists():
        return str(LOCAL_MODEL_DIR)
    return HF_MODEL_ID


@dataclass
class Prediction:
    label: str
    confidence: float
    info: DiseaseInfo


class LeafDiseaseDetector:
    def __init__(self, source: str | None = None, device: str | None = None):
        self.source = source or resolve_model_source()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(self.source)
        self.model = AutoModelForImageClassification.from_pretrained(self.source)
        self.model.to(self.device).eval()
        self.id2label = self.model.config.id2label

    def _label(self, idx: int) -> str:
        return self.id2label.get(idx) or self.id2label.get(str(idx)) or f"class_{idx}"

    @torch.no_grad()
    def predict(self, image: Union[str, Path, Image.Image], top_k: int = 3) -> List[Prediction]:
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = ImageOps.exif_transpose(image).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        probs = torch.softmax(self.model(**inputs).logits[0], dim=-1)
        values, indices = probs.topk(min(top_k, probs.numel()))
        results = []
        for v, i in zip(values.tolist(), indices.tolist()):
            label = self._label(int(i))
            results.append(Prediction(label=label, confidence=float(v), info=get_disease_info(label)))
        return results

    def save(self, directory: Union[str, Path] = LOCAL_MODEL_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(directory)
        self.processor.save_pretrained(directory)
        return directory
