# 🌿 Plant Leaf Disease Detector

A deep-learning web app that detects plant diseases from a photo of a leaf.
Upload an image (or use your camera) and the app identifies the **plant**, the **disease**
(or confirms it is healthy), shows the **confidence**, and gives **symptoms, treatment and prevention** advice.

## Features
- 38 classes across 14 crops (PlantVillage dataset)
- MobileNetV2 model fine-tuned on PlantVillage, about **95% validation accuracy**
- Streamlit web interface with image upload and camera capture
- Top-3 predictions with confidence scores and a low-confidence warning
- Command-line tool for batch predictions
- Optional training script to train on your own dataset
- Works on CPU, no GPU required

**Supported plants:** Apple, Blueberry, Cherry, Corn (Maize), Grape, Orange, Peach, Bell Pepper,
Potato, Raspberry, Soybean, Squash, Strawberry, Tomato.

## Project structure
```
leaf-disease-detector/
├── app.py                  # Streamlit web app
├── predict.py              # Command-line prediction
├── download_model.py       # Saves the model locally for offline use
├── train.py                # (Optional) train your own model
├── plant_disease/
│   ├── model.py            # Model loading + inference
│   └── disease_info.py     # Disease descriptions, treatment, prevention
├── tests/                  # Unit tests
├── requirements.txt
└── run.bat / run.sh        # One-click launchers
```

## Installation
Requires **Python 3.10 – 3.12**.

```bash
git clone https://github.com/<your-username>/leaf-disease-detector.git
cd leaf-disease-detector
python -m venv venv
# Windows:  venv\Scripts\activate
# Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Usage
### 1. Download the model (once, needs internet)
```bash
python download_model.py
```
This saves the model to `./model` so the app works **offline** afterwards.

### 2. Run the web app
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. Upload a leaf photo and see the result.

### 3. Command line
```bash
python predict.py leaf1.jpg leaf2.jpg
python predict.py leaf.jpg --json
```

### Tests
```bash
pytest
```

## How it works
1. The image is resized to 224×224 and normalized.
2. A **MobileNetV2** convolutional neural network (transfer learning from ImageNet,
   fine-tuned on the PlantVillage dataset) outputs a probability for each of the 38 classes.
3. The top class is mapped to a knowledge base with the disease cause, symptoms, treatment and prevention.

Pretrained model: [`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`](https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification)

## Train your own model (optional)
Download the [PlantVillage / New Plant Diseases dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset),
put one folder per class inside `dataset/`, then run:
```bash
python train.py --data dataset --epochs 5
```
The best model is saved to `./model` and the app uses it automatically.

## Tips for accurate results
- Photograph **one leaf**, filling most of the frame
- Use a plain background and good lighting
- The model is trained on the plants listed above; other plants give unreliable results

## Limitations
The model was trained mostly on lab-style photos (single leaf, plain background), so accuracy
is lower on cluttered field photos. It supports decision-making but does not replace an expert diagnosis.

## License
MIT
