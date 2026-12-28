import io
from collections import defaultdict

import pytest
from PIL import Image

from src.dataset import SPLITS_CSV, group_keys, read_splits, split_groups
from src.labels import DISEASE_DESCRIPTIONS, parse_class_name
from src.predict import interpret
from src.preprocessing import InvalidImageError, eval_transform, load_image, quality_warnings


def png(size, mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, "PNG")
    buffer.seek(0)
    return buffer


def test_labels():
    assert parse_class_name("Corn_(maize)___Common_rust_") == ("Corn", "Common rust")
    assert parse_class_name("Pepper,_bell___healthy") == ("Bell Pepper", "Healthy")


def test_interpret_sums_plant_probability():
    classes = ["Tomato___Early_blight", "Tomato___healthy", "Potato___healthy"]
    result = interpret([0.5, 0.3, 0.2], classes)
    assert (result.plant, result.disease, result.healthy) == ("Tomato", "Early blight", False)
    assert result.plant_confidence == pytest.approx(0.8)
    assert result.disease_confidence == 0.5


def test_same_leaf_gets_same_key():
    a = group_keys("Tomato___healthy", "x___GH_HL Leaf 259.1.JPG", {})
    b = group_keys("Tomato___healthy", "y___GH_HL Leaf 259.2 copy.JPG", {})
    assert a == b


def test_split_keeps_groups_whole():
    groups = {"A___healthy": [[f"A___healthy/{i}_{j}" for j in range(3)] for i in range(40)]}
    seen = defaultdict(set)
    for row in split_groups(groups):
        seen[row["group"]].add(row["split"])
    assert all(len(splits) == 1 for splits in seen.values())


@pytest.mark.skipif(not SPLITS_CSV.exists(), reason="run python -m src.dataset first")
def test_real_split_has_no_leakage():
    rows, classes = read_splits()
    seen = defaultdict(set)
    for row in rows:
        seen[row["group"]].add(row["split"])
    assert all(len(splits) == 1 for splits in seen.values())
    assert len({r["path"] for r in rows}) == len(rows)
    for split in ("train", "val", "test"):
        assert {r["class"] for r in rows if r["split"] == split} == set(classes)
    assert all(parse_class_name(c)[1] in DISEASE_DESCRIPTIONS for c in classes)


@pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\nbroken"])
def test_bad_files_are_rejected(data):
    with pytest.raises(InvalidImageError):
        load_image(io.BytesIO(data))


def test_tiny_image_rejected():
    with pytest.raises(InvalidImageError):
        load_image(png((10, 10)))


def test_transparent_image_becomes_rgb_tensor():
    image = load_image(png((300, 200), "RGBA"))
    assert image.mode == "RGB"
    assert eval_transform()(image).shape == (3, 224, 224)
    assert quality_warnings(image)  # a blank picture should warn
