"""Knowledge base that turns a raw model label into readable disease information.

Matching is keyword based, so it works with any label style, e.g.
"Tomato with Late Blight", "Tomato___Late_blight" or "tomato late blight".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

SUPPORTED_PLANTS = [
    "Apple", "Blueberry", "Cherry", "Corn (Maize)", "Grape", "Orange", "Peach",
    "Bell Pepper", "Potato", "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato",
]

_PLANT_KEYWORDS = [
    ("bell pepper", "Bell Pepper"), ("pepper", "Bell Pepper"), ("apple", "Apple"),
    ("blueberry", "Blueberry"), ("cherry", "Cherry"), ("maize", "Corn (Maize)"),
    ("corn", "Corn (Maize)"), ("grape", "Grape"), ("orange", "Orange"),
    ("citrus", "Orange"), ("peach", "Peach"), ("potato", "Potato"),
    ("raspberry", "Raspberry"), ("soybean", "Soybean"), ("squash", "Squash"),
    ("strawberry", "Strawberry"), ("tomato", "Tomato"),
]


@dataclass
class DiseaseInfo:
    plant: str
    disease: str
    is_healthy: bool
    cause: str = ""
    description: str = ""
    symptoms: List[str] = field(default_factory=list)
    treatment: List[str] = field(default_factory=list)
    prevention: List[str] = field(default_factory=list)


# (keywords, disease name, cause, description, symptoms, treatment, prevention)
# Order matters: more specific entries come first.
_DISEASES = [
    (["yellow leaf curl"], "Tomato Yellow Leaf Curl Virus", "Virus (TYLCV), spread by whiteflies",
     "A viral disease that stunts plants and sharply reduces fruit yield.",
     ["Upward curling, yellowing leaf edges", "Small, crumpled leaves", "Stunted growth and flower drop"],
     ["Remove and destroy infected plants", "Control whiteflies (yellow sticky traps, insecticidal soap, neem oil)", "There is no cure once a plant is infected"],
     ["Use TYLCV-resistant varieties", "Use insect netting on seedlings", "Remove weeds that host whiteflies"]),
    (["mosaic"], "Mosaic Virus", "Virus (e.g. Tomato mosaic virus), spread by contact and tools",
     "A highly contagious virus that produces mottled leaves and weak plants.",
     ["Light and dark green mottled (mosaic) pattern", "Distorted or fern-like leaves", "Reduced fruit set"],
     ["Remove and destroy infected plants", "Disinfect tools and wash hands after handling plants", "There is no chemical cure"],
     ["Plant resistant varieties", "Use certified virus-free seed", "Avoid tobacco use near plants"]),
    (["citrus greening", "huanglongbing", "haunglongbing"], "Citrus Greening (Huanglongbing)", "Bacterium (Candidatus Liberibacter), spread by the Asian citrus psyllid",
     "One of the most destructive citrus diseases; infected trees decline and eventually die.",
     ["Blotchy, uneven yellow mottling on leaves", "Small, lopsided, bitter fruit", "Twig dieback"],
     ["Remove infected trees to protect healthy ones", "Control psyllids with approved insecticides", "Good nutrition can prolong the life of infected trees"],
     ["Buy certified disease-free nursery trees", "Monitor regularly for psyllids", "Follow local quarantine rules"]),
    (["spider mite", "two spotted"], "Spider Mites (Two-spotted Spider Mite)", "Pest (Tetranychus urticae)",
     "Tiny mites that suck sap from leaves, common in hot, dry weather.",
     ["Fine yellow or white speckling on leaves", "Fine webbing on the underside of leaves", "Leaves turn bronze and dry out"],
     ["Spray leaves with a strong jet of water", "Apply insecticidal soap, neem oil or a miticide", "Remove heavily infested leaves"],
     ["Keep plants well watered", "Encourage predators such as ladybugs and predatory mites", "Inspect leaf undersides regularly"]),
    (["esca", "black measles"], "Esca (Black Measles)", "Fungal complex (Phaeomoniella, Phaeoacremonium spp.)",
     "A wood disease of grapevines that damages leaves and fruit and can kill vines.",
     ["'Tiger stripe' yellow or red patches between leaf veins", "Small dark spots on berries", "Sudden wilting of vines"],
     ["Prune out and destroy infected wood", "Protect large pruning wounds with a sealant or fungicide", "Replace badly affected vines"],
     ["Prune during dry weather", "Disinfect pruning tools", "Avoid large pruning wounds"]),
    (["northern leaf blight"], "Northern Leaf Blight", "Fungus (Exserohilum turcicum)",
     "A fungal disease of corn producing long cigar-shaped lesions.",
     ["Long, grey-green to tan cigar-shaped lesions", "Lesions merge and kill leaves"],
     ["Apply a fungicide if infection appears before tasseling"],
     ["Plant resistant hybrids", "Rotate crops and manage residue"]),
    (["isariopsis", "leaf blight"], "Isariopsis Leaf Spot (Leaf Blight)", "Fungus (e.g. Isariopsis / Exserohilum spp.)",
     "A fungal disease that causes large dead areas on leaves and reduces plant vigor.",
     ["Irregular brown to dark spots or long tan lesions", "Lesions merge and leaves die early", "Leaf drop"],
     ["Remove infected leaves", "Apply a suitable fungicide (e.g. mancozeb or copper-based)", "Improve air circulation"],
     ["Use resistant varieties", "Rotate crops and remove crop debris", "Avoid overhead watering"]),
    (["cercospora", "gray leaf spot", "grey leaf spot"], "Cercospora / Gray Leaf Spot", "Fungus (Cercospora zeae-maydis)",
     "A major fungal disease of corn that thrives in warm, humid weather.",
     ["Narrow, rectangular grey to tan lesions between veins", "Lesions merge and kill leaves", "Lower leaves affected first"],
     ["Apply a foliar fungicide (strobilurin or triazole) when disease appears", "Remove heavily infected leaves"],
     ["Plant resistant hybrids", "Rotate crops and till under residue", "Avoid continuous corn planting"]),
    (["common rust"], "Common Rust", "Fungus (Puccinia sorghi)",
     "A fungal disease producing rust-colored pustules on corn leaves.",
     ["Small, cinnamon-brown powdery pustules on both leaf surfaces", "Leaves yellow and die in severe cases"],
     ["Apply a fungicide early if infection is severe", "Remove badly infected leaves"],
     ["Plant resistant hybrids", "Plant early to avoid peak spore periods"]),
    (["cedar apple rust", "cedar rust"], "Cedar Apple Rust", "Fungus (Gymnosporangium juniperi-virginianae)",
     "A fungus that alternates between apple trees and juniper (cedar) trees.",
     ["Bright yellow-orange spots on the upper leaf surface", "Small tube-like growths under the leaf", "Early leaf drop"],
     ["Apply a fungicide (e.g. myclobutanil) from pink bud stage", "Remove infected leaves"],
     ["Remove nearby juniper/cedar hosts if possible", "Plant resistant apple varieties"]),
    (["scab"], "Apple Scab", "Fungus (Venturia inaequalis)",
     "The most common fungal disease of apples, worst in cool, wet springs.",
     ["Olive-green to black velvety spots on leaves", "Cracked, scabby spots on fruit", "Early leaf drop"],
     ["Apply fungicide (captan, sulfur or myclobutanil) during wet periods", "Remove infected leaves and fruit"],
     ["Rake and destroy fallen leaves", "Prune for good airflow", "Plant scab-resistant varieties"]),
    (["leaf scorch"], "Leaf Scorch", "Fungus (Diplocarpon earlianum)",
     "A fungal disease of strawberry that weakens plants and reduces yield.",
     ["Many small dark purple spots on leaves", "Spots merge and leaves look scorched", "Leaf edges dry out"],
     ["Remove infected leaves", "Apply a suitable fungicide (e.g. captan)"],
     ["Plant resistant varieties", "Use drip irrigation instead of overhead watering", "Renew beds every few years"]),
    (["leaf mold", "leaf mould"], "Leaf Mold", "Fungus (Passalora fulva)",
     "A fungal disease common in greenhouses and humid conditions.",
     ["Pale green or yellow spots on upper leaf surface", "Olive-green to grey velvety mold underneath", "Leaves wither and drop"],
     ["Remove infected leaves", "Reduce humidity and improve ventilation", "Apply a copper-based or chlorothalonil fungicide"],
     ["Space plants well", "Water at the base, not the leaves", "Use resistant varieties"]),
    (["septoria"], "Septoria Leaf Spot", "Fungus (Septoria lycopersici)",
     "A very common fungal disease of tomato leaves.",
     ["Many small circular spots with dark edges and grey centers", "Tiny black dots inside the spots", "Lower leaves yellow and fall"],
     ["Remove infected lower leaves", "Apply chlorothalonil, mancozeb or copper fungicide"],
     ["Mulch around plants", "Rotate crops for 2-3 years", "Avoid wetting the leaves"]),
    (["target spot"], "Target Spot", "Fungus (Corynespora cassiicola)",
     "A fungal disease that creates target-like rings on leaves.",
     ["Brown spots with concentric rings", "Yellow halo around spots", "Leaf drop"],
     ["Remove infected leaves", "Apply a suitable fungicide (e.g. chlorothalonil)"],
     ["Improve air circulation", "Avoid overhead irrigation", "Remove crop debris after harvest"]),
    (["early blight"], "Early Blight", "Fungus (Alternaria solani)",
     "A common fungal disease of tomato and potato that starts on older leaves.",
     ["Brown spots with concentric 'bullseye' rings", "Yellowing around spots", "Lower leaves affected first"],
     ["Remove infected leaves", "Apply chlorothalonil, mancozeb or copper fungicide"],
     ["Rotate crops", "Mulch to stop soil splashing onto leaves", "Water at the base of the plant"]),
    (["late blight"], "Late Blight", "Oomycete (Phytophthora infestans)",
     "A fast-spreading, very destructive disease (it caused the Irish potato famine).",
     ["Large, dark, water-soaked patches on leaves", "White fuzzy growth under leaves in humid weather", "Brown rot on tubers or fruit"],
     ["Remove and destroy infected plants immediately", "Apply fungicide (mancozeb, chlorothalonil or copper) to protect healthy plants"],
     ["Use certified disease-free seed potatoes", "Plant resistant varieties", "Avoid wet foliage and overcrowding"]),
    (["bacterial spot"], "Bacterial Spot", "Bacteria (Xanthomonas spp.)",
     "A bacterial disease that spots leaves and fruit, spread by water splash.",
     ["Small, dark, water-soaked spots on leaves", "Spots may have a yellow halo", "Raised, scabby spots on fruit"],
     ["Remove infected leaves", "Apply copper-based bactericide", "Avoid working with wet plants"],
     ["Use disease-free seed and transplants", "Rotate crops", "Avoid overhead watering"]),
    (["black rot"], "Black Rot", "Fungus (e.g. Botryosphaeria obtusa / Guignardia bidwellii)",
     "A fungal disease that rots fruit and spots leaves.",
     ["Brown leaf spots with purple edges ('frog-eye')", "Fruit turns black and shrivels", "Cankers on branches"],
     ["Remove infected fruit, leaves and dead wood", "Apply fungicide (captan or myclobutanil)"],
     ["Prune for good airflow", "Remove mummified fruit", "Keep the area clean of debris"]),
    (["powdery mildew"], "Powdery Mildew", "Fungus (e.g. Podosphaera spp.)",
     "A fungal disease that coats leaves in a white powder.",
     ["White to grey powdery patches on leaves", "Leaves curl, yellow and dry", "Reduced growth"],
     ["Apply sulfur, potassium bicarbonate or neem oil", "Remove badly infected leaves"],
     ["Plant in full sun", "Space plants for airflow", "Avoid excess nitrogen fertilizer"]),
    (["rust"], "Rust", "Fungus",
     "A fungal disease forming rust-colored pustules on leaves.",
     ["Orange to brown powdery pustules", "Yellowing leaves"],
     ["Remove infected leaves", "Apply a suitable fungicide"],
     ["Improve air circulation", "Use resistant varieties"]),
]


def _normalize(label: str) -> str:
    text = re.sub(r"[_(),\-]+", " ", str(label).lower())
    return re.sub(r"\s+", " ", text).strip()


def _has(text: str, keyword: str) -> bool:
    return re.search(r"\b" + re.escape(keyword) + r"\b", text) is not None


def _find_plant(text: str) -> str:
    for keyword, name in _PLANT_KEYWORDS:
        if _has(text, keyword):
            return name
    return "Unknown plant"


def get_disease_info(label: str) -> DiseaseInfo:
    """Return readable information for a raw model label. Never raises."""
    text = _normalize(label)
    plant = _find_plant(text)

    if _has(text, "healthy"):
        return DiseaseInfo(
            plant=plant, disease="Healthy", is_healthy=True, cause="None",
            description=f"The {plant.lower()} leaf looks healthy. No disease was detected.",
            prevention=["Keep watering and fertilizing on a regular schedule",
                        "Check leaves weekly for spots, discoloration or pests",
                        "Keep the area around plants free of weeds and debris"],
        )

    for keywords, name, cause, desc, symptoms, treatment, prevention in _DISEASES:
        if any(_has(text, k) for k in keywords):
            return DiseaseInfo(plant, name, False, cause, desc, list(symptoms), list(treatment), list(prevention))

    pretty = str(label).replace("___", " - ").replace("_", " ").strip()
    return DiseaseInfo(
        plant=plant, disease=pretty, is_healthy=False, cause="Unknown",
        description="A possible disease was detected. Consult a local agricultural extension officer for confirmation.",
        treatment=["Isolate the plant", "Remove visibly affected leaves", "Consult a plant health expert"],
        prevention=["Practice crop rotation", "Keep tools clean", "Avoid overhead watering"],
    )
