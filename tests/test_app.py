"""End-to-end test of the dashboard. Skipped until a trained model exists."""
import io

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.dataset import DATA_DIR, SPLITS_CSV, read_splits
from src.labels import parse_class_name
from src.model import BEST_MODEL_DIR

pytestmark = pytest.mark.skipif(
    not (BEST_MODEL_DIR / "config.json").exists() or not SPLITS_CSV.exists(),
    reason="needs a trained model and the dataset")


def start():
    return AppTest.from_file("../app.py", default_timeout=120).run()


def test_upload_predict_and_reset():
    rows, _ = read_splits()
    row = next(r for r in rows if r["split"] == "test" and r["class"] == "Tomato___Late_blight")
    app = start()
    app.file_uploader[0].upload("leaf.jpg", (DATA_DIR / row["path"]).read_bytes(), "image/jpeg").run()
    next(b for b in app.button if b.label == "Predict").click().run()
    assert not app.exception
    assert [m.value for m in app.metric] == list(parse_class_name(row["class"]))
    next(b for b in app.button if b.label == "Upload another image").click().run()
    assert not app.metric and not app.exception


def test_corrupt_upload_shows_error():
    app = start()
    app.file_uploader[0].upload("bad.png", b"not an image", "image/png").run()
    assert app.error and not app.exception


def test_unsupported_format_shows_error():
    buffer = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buffer, "GIF")
    app = start()
    app.file_uploader[0].upload("fake.jpg", buffer.getvalue(), "image/jpeg").run()
    assert "Unsupported" in app.error[0].value
