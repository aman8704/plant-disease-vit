"""Turn dataset class names into readable plant / disease labels.

A PlantVillage folder is named "<Plant>___<Disease>", e.g. "Tomato___Early_blight".
Both of our tasks are derived from that one string.
"""

PLANT_NAMES = {
    "Cherry_(including_sour)": "Cherry",
    "Corn_(maize)": "Corn",
    "Pepper,_bell": "Bell Pepper",
}

DISEASE_NAMES = {
    "Cercospora_leaf_spot Gray_leaf_spot": "Gray leaf spot (Cercospora)",
    "Esca_(Black_Measles)": "Esca (Black measles)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf blight (Isariopsis leaf spot)",
    "Haunglongbing_(Citrus_greening)": "Huanglongbing (Citrus greening)",
    "Spider_mites Two-spotted_spider_mite": "Two-spotted spider mite damage",
}

HEALTHY = "Healthy"
# Species-only data (Indian leaves): we know the plant, not its health.
NOT_ASSESSED = "Not assessed"

DISEASE_DESCRIPTIONS = {
    NOT_ASSESSED: "The model can only identify this plant. It was not trained to check its health.",
    HEALTHY: "No visible signs of the diseases this model knows about.",
    "Apple scab": "A fungal disease causing olive-green to black, velvety spots on leaves and scabby lesions on fruit. Spreads in cool, wet spring weather.",
    "Black rot": "A fungal disease causing brown spots, often with dark borders or tiny black dots, and rotting, shrivelled fruit. Removing infected debris helps control it.",
    "Cedar apple rust": "A fungal disease producing bright orange-yellow spots on apple leaves. The fungus needs both apple and juniper (cedar) trees to complete its life cycle.",
    "Powdery mildew": "A fungal disease that coats leaves with a white, powdery growth. Favoured by warm days, cool nights and humid, crowded plants.",
    "Gray leaf spot (Cercospora)": "A fungal disease causing narrow, rectangular grey-to-tan lesions between leaf veins. Common in warm, humid conditions.",
    "Common rust": "A fungal disease producing small, reddish-brown, powdery pustules on both leaf surfaces.",
    "Northern Leaf Blight": "A fungal disease causing long, cigar-shaped grey-green to tan lesions that can greatly reduce yield.",
    "Esca (Black measles)": "A complex fungal trunk disease of grapevines causing 'tiger-stripe' discolouration between veins and dark spots on berries.",
    "Leaf blight (Isariopsis leaf spot)": "A fungal disease causing irregular dark brown patches that can merge and cause early leaf drop.",
    "Huanglongbing (Citrus greening)": "A serious bacterial disease spread by psyllid insects, causing blotchy yellow leaves and bitter, misshapen fruit. There is no cure; report suspected cases.",
    "Bacterial spot": "A bacterial disease causing small, dark, water-soaked spots, often with yellow halos. Spreads through splashing water and contaminated seed or tools.",
    "Early blight": "A fungal disease causing brown spots with concentric 'target' rings, usually on older leaves first.",
    "Late blight": "A fast-spreading water-mould disease causing large dark, water-soaked patches, often with white growth underneath. Act quickly to stop its spread.",
    "Leaf scorch": "A fungal disease causing many small purple spots that merge until the leaf looks burnt.",
    "Leaf Mold": "A fungal disease causing pale yellow patches on top of leaves and olive-green mould underneath, mainly in humid greenhouses.",
    "Septoria leaf spot": "A fungal disease causing many small circular spots with grey centres and dark edges, starting on lower leaves.",
    "Two-spotted spider mite damage": "Tiny mites feed on leaf cells, causing fine yellow speckling and webbing. Worse in hot, dry conditions. (A pest, not an infection.)",
    "Target Spot": "A fungal disease causing brown lesions with faint concentric rings on leaves and fruit.",
    "Tomato Yellow Leaf Curl Virus": "A virus spread by whiteflies, causing upward-curled, yellow-edged leaves and stunted growth.",
    "Tomato mosaic virus": "A virus causing mottled light and dark green leaves and distortion. Spreads easily by hands and tools.",
}


def parse_class_name(class_name: str) -> tuple[str, str]:
    """'Corn_(maize)___Common_rust_' -> ('Corn', 'Common rust')."""
    raw_plant, raw_disease = class_name.split("___", 1)
    plant = PLANT_NAMES.get(raw_plant, raw_plant.replace("_", " "))
    if raw_disease == "healthy":
        return plant, HEALTHY
    if raw_disease == "not_assessed":
        return plant, NOT_ASSESSED
    disease = DISEASE_NAMES.get(raw_disease, raw_disease.replace("_", " ").strip())
    return plant, disease
