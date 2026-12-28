# 🌿 Plant Identification and Disease Detection with a Vision Transformer

Upload one photo of a leaf and get the plant species, whether it is healthy or diseased,
the disease name, confidence scores, the top 3 predictions and a short description.

Built with Python, PyTorch, Hugging Face Transformers (`google/vit-base-patch16-224`),
OpenCV, Pillow, Scikit-learn and Streamlit. Trained on PlantVillage (38 classes, 14 plants).

## How it works

```mermaid
flowchart LR
    A[Leaf photo] --> B[Validate and resize to 224x224]
    B --> C[Vision Transformer]
    C --> D[38 class probabilities]
    D --> E[Split class name]
    E --> F[Plant + confidence]
    E --> G[Disease + confidence + description]
```

**The Vision Transformer in simple words**

1. The image is cut into 196 small squares (patches) of 16x16 pixels.
2. Each patch becomes a list of numbers, plus a note of where it was in the image.
3. In 12 transformer blocks, every patch "looks at" every other patch (self-attention),
   so a spot on one side of the leaf can be related to yellowing on the other.
4. A special summary token collects the information, and a small final layer (the *head*)
   turns it into one score for each of the 38 classes.

**Transfer learning.** The model already learned general visual features from ImageNet.
We replace its 1000-class head with a 38-class head, keep the first 8 blocks frozen and
train the last 4 blocks and the head. In a short benchmark this roughly doubled training speed.

**Two tasks from one model.** A class such as `Tomato___Early_blight` contains both answers.

- Disease confidence is the probability of the winning class.
- Plant confidence is the sum of the probabilities of all classes of that plant.

## Project structure

| File | Purpose |
|---|---|
| `src/labels.py` | Splits class names into plant and disease; disease descriptions |
| `src/preprocessing.py` | Safe image loading, quality warnings, augmentation and resizing |
| `src/dataset.py` | Loads PlantVillage and makes the leakage-free split |
| `src/model.py` | Builds, freezes and loads the ViT |
| `src/train.py` | Training loop; saves the best model |
| `src/evaluate.py` | Test-set metrics, reports and plots |
| `src/predict.py` | Prediction for one image |
| `app.py` | Streamlit dashboard |
| `tests/` | Automated tests |
| `dataset/`, `models/` | Data and trained weights (not committed to Git) |
| `reports/` | Metrics, classification reports and plots |

## Setup (macOS)

You need Python 3.10 to 3.12, Git, and about 5 GB of free disk space.

```bash
cd plant_identification_vit
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

On Apple Silicon the GPU is used automatically (PyTorch "MPS").

## Dataset setup

[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) has about 54,000 leaf
photos in 38 folders named `<Plant>___<Disease>`. Only the colour images are needed
(about 1 GB plus Git history):

```bash
cd dataset
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git
cd PlantVillage-Dataset
git sparse-checkout set --no-cone '/raw/color/' '/leaf-map.json' '/README.md' '/CITATION.cff'
git checkout
cd ../..
python -m src.dataset      # writes dataset/splits.csv
```

Check the dataset's terms and cite its authors (see `CITATION.cff` in that repository)
if you publish work based on it.

**Classes**

| Plant | Categories |
|---|---|
| Apple | Apple scab, Black rot, Cedar apple rust, Healthy |
| Bell Pepper | Bacterial spot, Healthy |
| Blueberry | Healthy |
| Cherry | Powdery mildew, Healthy |
| Corn | Gray leaf spot, Common rust, Northern leaf blight, Healthy |
| Grape | Black rot, Esca, Leaf blight, Healthy |
| Orange | Huanglongbing |
| Peach | Bacterial spot, Healthy |
| Potato | Early blight, Late blight, Healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Leaf scorch, Healthy |
| Tomato | Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus, Healthy |

### Avoiding data leakage

PlantVillage contains several photos of the same physical leaf. A random split by image
would put near-copies in both training and testing. `src/dataset.py` groups photos using:

1. the dataset's official `leaf-map.json`;
2. leaf numbers in filenames (`Leaf 259.1`, `Leaf 259.2`);
3. blocks of consecutive shot numbers where there is no leaf information (a heuristic);
4. identical file contents.

Whole groups are then assigned to train (70%), validation (15%) or test (15%), class by class.

## Run

```bash
python -m src.train --epochs 3 --freeze-blocks 8   # about 1.5 hours on an M2
python -m src.evaluate                             # test-set results in reports/
python -m src.predict path/to/leaf.jpg             # one image
streamlit run app.py                               # web app at http://localhost:8501
pytest                                             # tests
```

The app loads the saved model from `models/best_model/` and never retrains.

Useful training options: `--batch-size 16` if you run out of memory,
`--freeze-blocks 0` to fine-tune everything (slower), `--limit 512 --epochs 1
--output-dir models/trial` for a quick trial. Keep the Mac plugged in, and prefix long
runs with `caffeinate -i` so it does not sleep.

## Results

Measured on 8,140 test images that were not used for training or model selection
(3 epochs, first 8 ViT blocks frozen, Apple M2, about 95 minutes of training).
Precision, recall and F1 are macro averages (every class counts equally).

| Task | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Combined (38 classes) | 98.39% | 98.01% | 97.99% | 97.98% |
| Plant (14) | 99.74% | 99.77% | 99.72% | 99.74% |
| Disease (21, including Healthy) | 98.50% | 97.62% | 97.18% | 97.37% |
| Healthy vs diseased | 99.85% | 99.80% | 99.83% | 99.82% |

Weakest classes by F1: Corn gray leaf spot (0.82, often mistaken for Northern leaf blight),
Tomato early blight (0.86), Corn Northern leaf blight (0.91), Tomato late blight (0.93).

![Training curves](reports/training_curves.png)
![Disease confusion matrix](reports/confusion_matrix_disease.png)

Full per-class reports and all confusion matrices are in [`reports/`](reports/).
These numbers describe PlantVillage-style photos only; see Limitations.

## Limitations

- PlantVillage photos show single leaves on plain backgrounds under controlled
  conditions. **Accuracy on real garden or field photos is expected to be much lower**,
  and has not been measured here.
- The model always answers with one of its 38 classes, even for an unsupported plant or a
  non-leaf image. The app's warnings are simple heuristics, not a reliable detector.
- Blueberry, Raspberry, Soybean, Orange and Squash have only one category each, so the
  model cannot tell healthy from diseased for them.
- Confidence scores are not calibrated probabilities.
- This is an educational project, not agricultural advice.

## Upgrading to multi-task learning

Keep the ViT backbone and replace the single head with two: one for the 14 plants and one
for the disease categories. Train with `loss = plant_loss + disease_loss`.
`src/labels.py` already derives both labels from a class name, so only `src/model.py`,
the dataset's returned labels and the loss in `src/train.py` need to change.

## Publishing to GitHub

`.gitignore` excludes the dataset, virtual environment and model weights (the weights are
about 330 MB; GitHub rejects files over 100 MB).

1. Create an empty repository on github.com (no README).
2. In this folder:

```bash
git init
git add .
git status            # check that no dataset, .venv or model files are listed
git commit -m "Plant identification and disease detection with ViT"
git branch -M main
git remote add origin https://github.com/<your-username>/plant-disease-vit.git
git push -u origin main
```

To share the trained model, upload `models/best_model/` to the Hugging Face Hub
(`hf auth login`, then `hf upload <your-username>/plant-disease-vit models/best_model`)
or attach a zip to a GitHub Release.
