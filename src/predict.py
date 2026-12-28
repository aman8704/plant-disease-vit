"""Predict plant and disease for one image.

Run:  python -m src.predict path/to/leaf.jpg
"""
import argparse
from dataclasses import dataclass

import torch

from src.labels import DISEASE_DESCRIPTIONS, HEALTHY, NOT_ASSESSED, parse_class_name
from src.model import BEST_MODEL_DIR, load_trained_model
from src.preprocessing import eval_transform, load_image

LOW_CONFIDENCE = 0.70


@dataclass
class Prediction:
    plant: str
    plant_confidence: float
    disease: str
    disease_confidence: float
    healthy: bool | None  # None = health was not assessed
    description: str
    top3: list  # [(plant, disease, probability), ...]


def interpret(probabilities: list[float], classes: list[str]) -> Prediction:
    """Turn 38 class probabilities into the two answers.

    disease confidence = probability of the winning class
    plant confidence   = sum over every class belonging to the same plant
    """
    ranked = sorted(range(len(classes)), key=lambda i: probabilities[i], reverse=True)
    plant, disease = parse_class_name(classes[ranked[0]])
    plant_probability = sum(p for p, c in zip(probabilities, classes) if parse_class_name(c)[0] == plant)
    return Prediction(
        plant=plant,
        plant_confidence=min(plant_probability, 1.0),
        disease=disease,
        disease_confidence=probabilities[ranked[0]],
        healthy=None if disease == NOT_ASSESSED else disease == HEALTHY,
        description=DISEASE_DESCRIPTIONS.get(disease, "No description available."),
        top3=[(*parse_class_name(classes[i]), probabilities[i]) for i in ranked[:3]],
    )


class Predictor:
    """Loads the saved model once; then predicts as many images as you like."""

    def __init__(self, model_dir=BEST_MODEL_DIR):
        self.model, self.device = load_trained_model(model_dir)
        self.classes = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.transform = eval_transform()

    def predict(self, image) -> Prediction:
        batch = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = self.model(pixel_values=batch).logits.softmax(-1)[0].cpu().tolist()
        return interpret(probabilities, self.classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    result = Predictor().predict(load_image(args.image))
    print(f"Plant:   {result.plant} ({result.plant_confidence:.1%})")
    status = {True: 'Healthy', False: 'Diseased', None: 'Not assessed'}[result.healthy]
    print(f"Status:  {status}")
    print(f"Disease: {result.disease} ({result.disease_confidence:.1%})")
    print(result.description)
    print("Top 3:", *(f"\n  {p} - {d}: {s:.1%}" for p, d, s in result.top3))


if __name__ == "__main__":
    main()
