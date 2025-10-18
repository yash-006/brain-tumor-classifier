
# 🧠 Brain Tumor MRI Image Classification

## 📘 Project Overview
This project aims to automatically classify brain MRI images into four categories using deep learning techniques:
- **Glioma Tumor**
- **Meningioma Tumor**
- **No Tumor**
- **Pituitary Tumor**

The goal is to assist in early detection of brain tumors through automated image analysis.

---

## 🧩 Technologies Used
- **Python 3.10**
- **TensorFlow / Keras**
- **NumPy, PIL, Matplotlib**
- **Streamlit** (for web-based app interface)
- **Scikit-learn** (for evaluation metrics)

---

## 📂 Project Structure
```
Brain-Tumor-Classifier/
│
├── data/
│   ├── raw/              # Original dataset
│   ├── processed/        # Preprocessed & split data
│
├── models/               # Saved trained models & confusion matrix
│
├── src/
│   ├── data.py           # Data loading and preprocessing
│   ├── model.py          # Model architecture (MobileNetV2, Custom CNN)
│   ├── train.py          # Training script for transfer learning
│   ├── finetune.py       # Fine-tuning script for MobileNetV2
│   ├── custom_cnn.py     # Custom CNN training script
│   ├── evaluate.py       # Model evaluation script
│
├── app.py                # Streamlit web app
├── requirements.txt      # Dependencies list
└── README.md             # Project documentation
```

---

## 🧠 Models Implemented

### 1️⃣ MobileNetV2 (Fine-tuned)
- Base model: **MobileNetV2 (pretrained on ImageNet)**
- Fine-tuned with custom MRI dataset
- Validation Accuracy: **~87%**
- Test Accuracy: **~87%**
- Saved model: `models/mobilenetv2_finetuned.keras`

### 2️⃣ Custom CNN
- 3 Conv2D + MaxPooling2D layers
- GlobalAveragePooling + Dropout regularization
- Validation Accuracy: **~76%**
- Saved model: `models/custom_cnn.keras`

---

## 📊 Evaluation Results

| Metric | MobileNetV2 | Custom CNN |
|--------|--------------|-------------|
| Validation Accuracy | 87.25% | 76.49% |
| Test Accuracy | 87.0% | 34.4% |
| Loss | 0.41 | 0.69 |

Confusion matrix: `models/confusion_matrix_test.png`

---

## 🚀 Streamlit App

**File:** `app.py`  
**Run the app locally:**

```bash
# Activate virtual environment
.venv\Scriptsctivate

# Install dependencies
pip install -r requirements.txt

# Run Streamlit app
streamlit run app.py
```

**Features:**
- Upload an MRI image (`.jpg`, `.jpeg`, `.png`)
- Displays predicted tumor type with confidence score
- Shows class probabilities in JSON format

---

## 🧾 Example Output

```
Tumor Type: glioma
Confidence: 98.41%
Class Probabilities:
{
  "glioma": "98.41%",
  "meningioma": "0.21%",
  "no_tumor": "0.71%",
  "pituitary": "0.67%"
}
```

---

## 👨‍💻 Author
**Name:** Yash Srivastava  
**Role:** Student – AI/ML Course (GUVI HCL)

---

## 🏁 Conclusion
The Brain Tumor MRI Classifier successfully identifies different tumor types using MRI scans.  
MobileNetV2 provided higher accuracy due to its pretrained features and fine-tuning on medical images.  
This model can be integrated into clinical tools for early detection and diagnostic assistance.
