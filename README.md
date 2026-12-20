# 🧠 Brain Tumor MRI Classification

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-orange)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![Status](https://img.shields.io/badge/Status-Research%20prototype-lightgrey)

A deep learning pipeline and web app that classifies brain MRI scans into four categories: **glioma**, **meningioma**, **pituitary tumor**, and **no tumor**. It compares a fine-tuned **MobileNetV2** against a **custom CNN baseline**, and ships with a Streamlit app for interactive predictions.

> ⚠️ **Medical disclaimer:** This is an academic research prototype. It is **not** a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified radiologist or physician.

---

## 📑 Table of Contents
1. [Highlights](#-highlights)
2. [Results](#-results)
3. [Dataset](#-dataset)
4. [Project Structure](#-project-structure)
5. [Setup](#-setup)
6. [Usage](#-usage)
7. [Model Details](#-model-details)
8. [Streamlit App](#-streamlit-app)
9. [Limitations](#-limitations)
10. [Future Work](#-future-work)
11. [Author](#-author)

---

## ✨ Highlights
- **4-class classification:** glioma, meningioma, no tumor, pituitary
- **Two models compared:** fine-tuned MobileNetV2 (transfer learning) vs. custom 3-block CNN
- **Two-stage fine-tuning:** train a new head on a frozen base, then unfreeze the last 40 layers at a lower learning rate
- **Explainability:** Grad-CAM heatmaps show which regions drove a prediction
- **Interactive app:** top-3 predictions, class probability chart, and short tumor-type information
- **Reproducible pipeline:** data preparation, EDA, training, and evaluation as separate scripts

---

## 📊 Results

Evaluated on a held-out test set of 246 images.

| Metric | MobileNetV2 (fine-tuned) | Custom CNN |
|---|---|---|
| Validation accuracy | **88.84%** | 80.08% |
| Test accuracy | **88.21%** | _not yet re-evaluated on the test set_ |
| Macro F1-score | **0.88** | 0.78 |

**Takeaway:** Transfer learning from ImageNet gives a clear gain (~9 points of validation accuracy) over a small CNN trained from scratch on a dataset of this size.

Plots and confusion matrices are saved in `models/`:
- `confusion_matrix_test.png` (MobileNetV2, test set)
- `confusion_matrix_custom_cnn.png` (custom CNN)
- `accuracy_plot.png`, `loss_plot.png` (training curves)
- `class_distribution.png` (EDA)

---

## 🗂️ Dataset

| Split | Images |
|---|---|
| Train | 1,695 |
| Validation | 502 |
| Test | 246 |

- **Classes:** `glioma`, `meningioma`, `no_tumor`, `pituitary`
- **Source:** _add dataset name and link here (e.g., Kaggle page) and its license_
- **Expected layout** in `data/raw/`: either pre-split `train/`, `valid/`, `test/` folders, or one folder per class (which `prepare_data.py` splits 80/20 with a fixed seed of 42)

---

## 📂 Project Structure
```
Brain-Tumor-Classifier/
├── data/
│   ├── raw/                  # Original dataset (train / valid / test)
│   └── processed/            # train/ and val/ created by prepare_data.py
├── models/                   # Saved models, plots, confusion matrices
├── scripts/
│   └── prepare_data.py       # Builds data/processed/{train,val}
├── src/
│   ├── data.py               # tf.data pipeline + augmentation
│   ├── model.py              # Model builders (custom CNN, transfer model)
│   ├── eda.py                # Class distribution plot
│   ├── train.py              # Frozen-base transfer learning
│   ├── finetune.py           # Two-stage MobileNetV2 fine-tuning
│   ├── custom_cnn.py         # Custom CNN training
│   ├── evaluate.py           # MobileNetV2 evaluation on test set
│   └── evaluate_custom_cnn.py# Custom CNN evaluation
├── app.py                    # Streamlit web app
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

**Requirements:** Python 3.10

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd Brain-Tumor-Classifier

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

Place the dataset in `data/raw/` as described in [Dataset](#-dataset).

---

## 🚀 Usage

Run all commands from the project root.

```bash
# 1. Prepare train/val splits
python scripts/prepare_data.py

# 2. (Optional) Explore class balance
python -m src.eda

# 3. Train the MobileNetV2 model (frozen base, then fine-tune last 40 layers)
python -m src.finetune

# 4. Train the custom CNN baseline
python -m src.custom_cnn

# 5. Evaluate on the test set
python -m src.evaluate
python -m src.evaluate_custom_cnn

# 6. Launch the web app
streamlit run app.py
```

Trained models are saved to `models/mobilenetv2_finetuned.keras` and `models/custom_cnn.keras`.

---

## 🧠 Model Details

### MobileNetV2 (fine-tuned)
| Item | Setting |
|---|---|
| Base | MobileNetV2, ImageNet weights, input 224×224×3 |
| Head | GlobalAveragePooling → Dense(128, ReLU) → Dropout(0.3) → Dense(4, softmax) |
| Stage 1 | Frozen base, Adam 1e-4, 10 epochs |
| Stage 2 | Last 40 base layers unfrozen, Adam 1e-5, 10 epochs |
| Loss | Categorical cross-entropy |

### Custom CNN (baseline)
| Item | Setting |
|---|---|
| Architecture | 3 × (Conv2D → BatchNorm → MaxPool) with 32/64/128 filters |
| Head | GlobalAveragePooling → Dense(128) → BatchNorm → Dropout(0.4) → Dense(4, softmax) |
| Augmentation | Flip, rotation (0.2), zoom (0.1), contrast (0.1) |
| Training | Adam 1e-4, up to 30 epochs, EarlyStopping + ReduceLROnPlateau + ModelCheckpoint |

### Preprocessing
Images are resized to 224×224, converted to RGB, and scaled to [0, 1]. Training data is augmented with random flips, rotations, and zoom; validation and test data are not.

---

## 🖥️ Streamlit App

```bash
streamlit run app.py
```

**Features**
- Upload an MRI image (`.jpg`, `.jpeg`, `.png`)
- Choose between the fine-tuned MobileNetV2 and the custom CNN
- Predicted class with confidence score and top-3 predictions
- Class probability bar chart
- Grad-CAM heatmap overlay
- Short information about the predicted tumor type

**Example output**
```
Tumor Type: glioma
Confidence: 98.41%

Class Probabilities:
  glioma      98.41%
  meningioma   0.21%
  no_tumor     0.71%
  pituitary    0.67%
```

> `app.py` resolves model paths relative to its parent directory. If you keep it in the project root, make sure `PROJECT_ROOT` points to the folder that contains `models/`.

---

## ⚠️ Limitations
- Small dataset (about 2.4k images); results may not generalize to other scanners, hospitals, or MRI sequences
- 2D slices only, with no 3D or multi-sequence context
- Not clinically validated, and confidence scores are not calibrated probabilities
- The custom CNN has not been re-evaluated on the held-out test set

---

## 🔭 Future Work
- Evaluate on an external dataset to measure real-world generalization
- Try larger backbones (EfficientNet, ResNet) and compare
- Add probability calibration and uncertainty estimates
- Use k-fold cross-validation and report confidence intervals
- Containerize with Docker and deploy the app (Streamlit Cloud / Hugging Face Spaces)

---

## 👨‍💻 Author
**Name:** Yash Srivastava
**Role:** Student, AI/ML Course (GUVI HCL)

---

## 📄 License
_Add a license (e.g., MIT) and cite the dataset source and license here._

**Live demo:** https://btclassifier.streamlit.app
