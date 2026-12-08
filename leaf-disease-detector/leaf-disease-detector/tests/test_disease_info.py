import pytest

from plant_disease.disease_info import get_disease_info

CASES = [
    ("Apple Scab", "Apple", "Apple Scab", False),
    ("Apple___Cedar_apple_rust", "Apple", "Cedar Apple Rust", False),
    ("Healthy Apple", "Apple", "Healthy", True),
    ("Corn (Maize) with Cercospora and Gray Leaf Spot", "Corn (Maize)", "Cercospora / Gray Leaf Spot", False),
    ("Corn_(maize)___Common_rust_", "Corn (Maize)", "Common Rust", False),
    ("Corn (Maize) with Northern Leaf Blight", "Corn (Maize)", "Northern Leaf Blight", False),
    ("Grape with Esca (Black Measles)", "Grape", "Esca (Black Measles)", False),
    ("Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape", "Isariopsis Leaf Spot (Leaf Blight)", False),
    ("Grape with Black Rot", "Grape", "Black Rot", False),
    ("Orange___Haunglongbing_(Citrus_greening)", "Orange", "Citrus Greening (Huanglongbing)", False),
    ("Pepper,_bell___Bacterial_spot", "Bell Pepper", "Bacterial Spot", False),
    ("Potato with Early Blight", "Potato", "Early Blight", False),
    ("Potato___Late_blight", "Potato", "Late Blight", False),
    ("Squash with Powdery Mildew", "Squash", "Powdery Mildew", False),
    ("Strawberry___Leaf_scorch", "Strawberry", "Leaf Scorch", False),
    ("Tomato with Leaf Mold", "Tomato", "Leaf Mold", False),
    ("Tomato___Septoria_leaf_spot", "Tomato", "Septoria Leaf Spot", False),
    ("Tomato with Spider Mites or Two-spotted Spider Mite", "Tomato", "Spider Mites (Two-spotted Spider Mite)", False),
    ("Tomato___Target_Spot", "Tomato", "Target Spot", False),
    ("Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato", "Tomato Yellow Leaf Curl Virus", False),
    ("Tomato Mosaic Virus", "Tomato", "Mosaic Virus", False),
    ("Healthy Tomato Plant", "Tomato", "Healthy", True),
    ("Raspberry___healthy", "Raspberry", "Healthy", True),
]


@pytest.mark.parametrize("label,plant,disease,healthy", CASES)
def test_labels(label, plant, disease, healthy):
    info = get_disease_info(label)
    assert (info.plant, info.disease, info.is_healthy) == (plant, disease, healthy)


def test_unknown_label_never_crashes():
    info = get_disease_info("something_totally_new")
    assert info.disease and not info.is_healthy
