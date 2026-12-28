"""The Vision Transformer and how we save/load it.

ViT cuts a 224x224 image into 196 patches of 16x16 pixels, treats them like words
in a sentence, lets them "attend" to each other through 12 transformer blocks, and
classifies using a special summary token.

To upgrade to multi-task learning later: keep the backbone (`model.vit`), replace
`model.classifier` with two Linear heads (plant, disease) and add their losses.
"""
from pathlib import Path

import torch
from transformers import ViTForImageClassification

PRETRAINED = "google/vit-base-patch16-224"
ROOT = Path(__file__).resolve().parents[1]
BEST_MODEL_DIR = ROOT / "models" / "best_model"


def get_device() -> torch.device:
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(classes: list[str], freeze_blocks: int = 0) -> ViTForImageClassification:
    """Pretrained ViT with a new head sized for our classes.

    freeze_blocks > 0 keeps the patch embedding and that many early blocks fixed,
    which trains faster.
    """
    model = ViTForImageClassification.from_pretrained(
        PRETRAINED,
        num_labels=len(classes),
        id2label=dict(enumerate(classes)),
        label2id={name: i for i, name in enumerate(classes)},
        ignore_mismatched_sizes=True,  # the original head had 1000 ImageNet classes
    )
    if freeze_blocks:
        blocks = [m for name, m in model.vit.named_modules() if name.split(".")[-1].isdigit()
                  and name.split(".")[-2] in ("layer", "layers")]
        for module in [model.vit.embeddings, *blocks[:freeze_blocks]]:
            module.requires_grad_(False)
    return model


def copy_weights_from(model, source_dir: Path) -> None:
    """Warm start: reuse an earlier model, including head rows for shared classes."""
    source = ViTForImageClassification.from_pretrained(source_dir, local_files_only=True)
    model.vit.load_state_dict(source.vit.state_dict())
    with torch.no_grad():
        for name, old_index in source.config.label2id.items():
            new_index = model.config.label2id[name]
            model.classifier.weight[new_index] = source.classifier.weight[old_index]
            model.classifier.bias[new_index] = source.classifier.bias[old_index]


def load_trained_model(model_dir: Path = BEST_MODEL_DIR, device: torch.device | None = None):
    """Load our saved model from disk. Never downloads or trains."""
    if not (Path(model_dir) / "config.json").exists():
        raise FileNotFoundError(f"No trained model in {model_dir}. Train one first:  python -m src.train")
    model = ViTForImageClassification.from_pretrained(model_dir, local_files_only=True)
    device = device or get_device()
    return model.to(device).eval(), device
