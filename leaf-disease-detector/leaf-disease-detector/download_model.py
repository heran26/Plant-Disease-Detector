"""Download the model once and save it to ./model so the app works offline.

Usage:  python download_model.py
"""
from plant_disease.model import HF_MODEL_ID, LeafDiseaseDetector

if __name__ == "__main__":
    print(f"Downloading {HF_MODEL_ID} ...")
    detector = LeafDiseaseDetector(source=HF_MODEL_ID)
    path = detector.save()
    print(f"Saved to {path} ({len(detector.id2label)} classes). The app now works offline.")
