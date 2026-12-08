# 🌿 Plant Leaf Disease Detector

A deep-learning web app that detects plant diseases from a photo of a leaf.
Upload an image or take a photo, and the app identifies the **plant** and the **disease** (or confirms the leaf is healthy). It also shows the **confidence score** and gives **symptoms, treatment and prevention** advice.

![Python](https://img.shields.io/badge/Python-3.10%20|%203.11%20|%203.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## ✨ Features

- 🔍 Detects **38 classes** (diseases and healthy leaves) across **14 crops**
- 🧠 **MobileNetV2** deep-learning model fine-tuned on the PlantVillage dataset (~95% validation accuracy)
- 🖼️ Upload an image or capture one with your **camera**
- 📊 Shows the **top 3 predictions** with confidence scores
- ⚠️ Warns you when the model is **not confident**
- 💊 Gives **symptoms, treatment and prevention** advice for each disease
- 💻 Runs on a normal **CPU**, so no GPU is needed
- 📴 Works **offline** after the first model download
- 🛠️ Includes a command-line tool and an optional training script

## 🌱 Supported Plants

Apple · Blueberry · Cherry · Corn (Maize) · Grape · Orange · Peach · Bell Pepper · Potato · Raspberry · Soybean · Squash · Strawberry · Tomato

## 🦠 Detectable Diseases

| Plant | Diseases |
|-------|----------|
| Apple | Apple Scab, Black Rot, Cedar Apple Rust |
| Cherry | Powdery Mildew |
| Corn (Maize) | Cercospora / Gray Leaf Spot, Common Rust, Northern Leaf Blight |
| Grape | Black Rot, Esca (Black Measles), Isariopsis Leaf Spot |
| Orange | Citrus Greening (Huanglongbing) |
| Peach | Bacterial Spot |
| Bell Pepper | Bacterial Spot |
| Potato | Early Blight, Late Blight |
| Squash | Powdery Mildew |
| Strawberry | Leaf Scorch |
| Tomato | Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus |

The model also recognizes healthy leaves of every supported plant.

---

## 📁 Project Structure

```
leaf-disease-detector/
├── app.py                  # Streamlit web app
├── predict.py              # Command-line prediction tool
├── download_model.py       # Downloads and saves the model for offline use
├── train.py                # (Optional) Train your own model
├── plant_disease/
│   ├── __init__.py
│   ├── model.py            # Model loading and prediction
│   └── disease_info.py     # Disease descriptions, treatment and prevention
├── tests/
│   └── test_disease_info.py
├── .streamlit/
│   └── config.toml         # App theme settings
├── requirements.txt
├── run.bat                 # One-click launcher (Windows)
├── run.sh                  # One-click launcher (Mac/Linux)
├── LICENSE
└── README.md
```

---

## 🚀 Installation

**Requirements:** Python 3.10, 3.11 or 3.12

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/leaf-disease-detector.git
cd leaf-disease-detector
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
```
Activate it:
```bash
# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

**3. Install the dependencies**
```bash
pip install -r requirements.txt
```

**4. Download the model (one time only, needs internet)**
```bash
python download_model.py
```
This saves the model into a `model/` folder so the app works offline afterwards.

---

## ▶️ Usage

### Web App
```bash
streamlit run app.py
```
Your browser opens at **http://localhost:8501**. Upload a leaf photo and the result appears right away.

On Windows you can also double-click **`run.bat`**. On Mac or Linux, run `./run.sh`.

### Command Line
```bash
# One image
python predict.py leaf.jpg

# Several images
python predict.py leaf1.jpg leaf2.jpg leaf3.jpg

# JSON output
python predict.py leaf.jpg --json
```

Example output:
```
leaf.jpg
  Result: Tomato - Late Blight (93.0%)
    also possible: Tomato - Early Blight (4.0%)
  Treatment: Remove and destroy infected plants immediately; Apply fungicide ...
```

### Run Tests
```bash
pytest
```

---

## 🧠 How It Works

1. **Preprocessing:** The leaf image is resized to 224×224 pixels and normalized.
2. **Classification:** A **MobileNetV2** convolutional neural network gives a probability for each of the 38 classes. The network was pretrained on ImageNet and then fine-tuned on the PlantVillage dataset (transfer learning).
3. **Diagnosis:** The class with the highest probability is matched to a built-in knowledge base. The knowledge base provides the cause, symptoms, treatment and prevention for that disease.

```
Leaf Image ──► Resize & Normalize ──► MobileNetV2 CNN ──► Disease Class + Confidence ──► Treatment Advice
```

**Model:** [linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification](https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification)

**Dataset:** [PlantVillage / New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)

---

## 🏋️ Train Your Own Model (Optional)

The app works with the pretrained model, so you don't need to train anything. To train on your own data, put your images in one folder per class:

```
dataset/
├── Tomato___Late_blight/
│   ├── img1.jpg
│   └── img2.jpg
├── Tomato___healthy/
└── Potato___Early_blight/
```

Then run:
```bash
python train.py --data dataset --epochs 5
```

The best model is saved into `model/`, and the app uses it automatically.

---

## 📸 Tips for Best Results

- Photograph **one leaf** and let it fill most of the picture
- Use a **plain background** and **good lighting**
- Make sure the image is **sharp and in focus**
- Use only the **supported plants** listed above

## ⚠️ Limitations

- The model was trained mostly on lab-style photos (a single leaf on a plain background), so it is less accurate on busy field photos.
- It can only recognize the 14 supported plants.
- This tool supports decision-making. It does **not** replace a diagnosis from an agricultural expert.

---

## 🔮 Future Improvements

- Add more plants and diseases
- Build a mobile app version
- Add multiple languages
- Detect several leaves in one photo

---

## 🛠️ Built With

- [Python](https://www.python.org/)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Streamlit](https://streamlit.io/)
- [Pillow](https://python-pillow.org/)

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgements

- The PlantVillage dataset creators
- [linkanjarad](https://huggingface.co/linkanjarad) for the pretrained model
- The Hugging Face and Streamlit communities
