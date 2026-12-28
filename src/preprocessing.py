"""Image loading, validation and transforms (Pillow + OpenCV + torchvision)."""
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

IMAGE_SIZE = 224
# google/vit-base-patch16-224 was pretrained with pixels scaled to [-1, 1].
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
MIN_SIDE = 32
MAX_PIXELS = 40_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP"}


class InvalidImageError(ValueError):
    """Raised with a user-friendly message when an upload cannot be used."""


def train_transform():
    """Random changes so the model sees a slightly different picture each epoch."""
    return transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def random_background(image: Image.Image) -> Image.Image:
    """Replace a pure white cut-out background with a random plain, noisy one.

    Stops the model from using "white background" as a clue for the plant.
    """
    pixels = np.array(image)
    mask = (pixels.min(axis=2) > 240)[..., None]
    colour = torch.randint(60, 236, (3,)).numpy()
    noise = torch.randn(pixels.shape[:2]).numpy()[..., None] * float(torch.rand(1)) * 30
    background = np.clip(colour + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(np.where(mask, background, pixels).astype(np.uint8))


def eval_transform():
    """No randomness: used for validation, testing and the app."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def load_image(source) -> Image.Image:
    """Open a path or file-like object safely and return an upright RGB image."""
    try:
        image = Image.open(source)
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImageError(f"Unsupported image format: {image.format}. Use JPG, PNG, WEBP or BMP.")
        width, height = image.size  # read from the header, before decoding pixels
        if width * height > MAX_PIXELS:
            raise InvalidImageError("Image is too large (over 40 megapixels).")
        if min(width, height) < MIN_SIDE:
            raise InvalidImageError(f"Image is too small; each side needs at least {MIN_SIDE} pixels.")
        image = ImageOps.exif_transpose(image)  # respect phone camera rotation
        if image.mode in ("RGBA", "LA", "P"):  # put transparent areas on white
            rgba = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        return image.convert("RGB")
    except InvalidImageError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
        raise InvalidImageError("This file is not a readable image (it may be corrupted).") from error


def quality_warnings(image: Image.Image) -> list[str]:
    """Rough OpenCV checks. They only warn; they are heuristics, not a leaf detector."""
    rgb = np.array(image.resize((256, 256)))
    warnings = []
    if cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() < 40:
        warnings.append("The image looks blurry. A sharper photo may give a better result.")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    # hues from brown/yellow through green (OpenCV hue runs 0-179)
    plant_coloured = cv2.inRange(hsv, (8, 40, 30), (95, 255, 255))
    if plant_coloured.mean() / 255 < 0.08:
        warnings.append("Very little leaf-like colour found. Is this a photo of a plant leaf?")
    return warnings
