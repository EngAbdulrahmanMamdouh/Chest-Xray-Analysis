
# 🩻 AI-Powered Chest X-ray Analysis

### Multi-Label Chest X-ray Classification using Deep Learning

An educational AI project that explores multi-label chest X-ray classification using DenseNet121, Transfer Learning, Fine-Tuning, Grad-CAM, and automated reporting.

---

## 📌 Project Overview

This project aims to build a deep learning system that analyzes chest X-ray images and predicts five different radiographic findings.

The system also integrates Grad-CAM to visualize image regions that influence model predictions and provides automated CSV reports.

## 🎯 Project Objectives

- Build a multi-label chest X-ray classification model.
- Apply Transfer Learning using DenseNet121.
- Improve model performance through Fine-Tuning.
- Address class imbalance using weighted loss.
- Optimize classification thresholds.
- Visualize model behavior using Grad-CAM.
- Develop an interactive web application using Streamlit.

## 📊 Dataset

**NIH ChestX-ray14 Dataset**

- Total images: 112,120
- Unique patients: 30,805
- Image input size: 224 × 224
- Task: Multi-Label Classification

### Dataset Split

| Split | Images |
|---|---:|
| Training | 78,566 |
| Validation | 16,106 |
| Testing | 17,448 |

Patient-wise splitting was used to prevent patient overlap between the subsets.

## 🧠 Model Architecture

**DenseNet121**

The model uses ImageNet pretrained weights as the starting point.

### Training Strategy

1. Transfer Learning: Initially freeze the feature extractor.
2. Replace the classifier with a five-output classification layer.
3. Fine-tune Dense Block 4 and Norm 5.
4. Use BCEWithLogitsLoss with positive class weights.
5. Optimize classification thresholds using validation data.

### Classification Classes

1. Atelectasis
2. Effusion
3. Pneumothorax
4. Cardiomegaly
5. Pneumonia

## 📈 Model Evaluation

Fine-tuned model results on the held-out test set:

| Metric | Score |
|---|---:|
| Macro F1-Score | 26.28% |
| Micro F1-Score | 33.15% |
| Overall Label Accuracy | 88.76% |
| Exact Match Accuracy | 61.03% |

### Per-Class F1-Score

| Class | F1-Score |
|---|---:|
| Atelectasis | 29.49% |
| Effusion | 41.98% |
| Pneumothorax | 31.47% |
| Cardiomegaly | 23.22% |
| Pneumonia | 5.24% |

The model has limitations, especially for underrepresented classes.

## 🔍 Explainable AI - Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions that influence the model's output for a selected class.

These visualizations help explore model behavior but do not establish the presence or precise location of a medical condition.

## ⚙️ Technologies Used

- Python
- PyTorch
- Torchvision
- DenseNet121
- Transfer Learning
- Grad-CAM
- Pandas
- NumPy
- Matplotlib
- Streamlit

## 📁 Project Structure

```text
Chest-Xray-Analysis/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── notebooks/
│   └── AI_Powered_Chest_X_Ray.ipynb
│
├── models/
│   └── README.md
│
├── reports/
│   ├── chest_xray_report.csv
│   └── chest_xray_summary.csv
│
└── src/
    ├── model.py
    ├── gradcam.py
    └── report.py
```

## 🚀 Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Chest-Xray-Analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the model

The trained model checkpoint is stored separately on Google Drive.

Configure the environment variable:

```text
GDRIVE_FILE_ID=YOUR_GOOGLE_DRIVE_FILE_ID
```

Alternatively, configure `GDRIVE_FILE_ID` using Streamlit Secrets.

### 4. Run the application

```bash
streamlit run app.py
```

## 🖥️ Application Features

- Project Dashboard
- Dataset and Model Information
- Model Performance Visualization
- Chest X-ray Image Upload
- Five-Class Prediction Results
- Grad-CAM Visualization
- Automated CSV Reporting

## ⚠️ Disclaimer

This project is intended strictly for educational and research purposes.

It is not a clinically validated diagnostic system and must not be used for medical diagnosis, treatment decisions, or patient management.

## 📚 Dataset Reference

NIH ChestX-ray14 Dataset.

Wang et al., "ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases."

---

**Project:** AI-Powered Chest X-ray Analysis

**Architecture:** DenseNet121

**Task:** Multi-Label Classification
