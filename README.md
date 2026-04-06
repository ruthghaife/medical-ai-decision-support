# 🏥 Medical AI Decision Support System

> **Author:** Ghaife Mabu Ruth | ruthghaifemaburuth@gmail.com  
> **Institution:** GNA University, Phagwara, India (B.Sc. Information Technology)  
> **TEEP Domains Covered:** Precision Medicine · AI Healthcare · Big Data · Clinical Analytics

---

## 📌 Project Overview

A complete AI-powered clinical decision support platform demonstrating precision medicine analytics through two independent predictive tasks: **diabetes risk classification** and **30-day hospital readmission prediction**. Built using six ML models with full model comparison, calibration analysis, feature explainability, and a population health dashboard.

This project directly mirrors the research conducted at:
- **Feng Chia University TEEP #1543** — AI + LLM for precision medicine with partner hospitals
- **Fu Jen Catholic University TEEP #1604** — AI-Driven 3D Knowledge Sphere for Healthcare Decision Systems
- **Chang Gung University TEEP #956** — ML for reliability prediction in electronic/biomedical systems
- **Taipei Medical University programs** — Clinical data analytics and AI-driven decision support

---

## 🎯 What This Project Demonstrates

| Module | Task | Key Metric |
|--------|------|-----------|
| Diabetes Prediction | Binary classification on 8 clinical features | AUC > 0.85 |
| Readmission Prediction | 30-day hospital readmission risk | AUC > 0.80 |
| Feature Explainability | Permutation importance (model-agnostic) | Top: Glucose, BMI |
| Population Dashboard | Clinical EDA + correlation analysis | Segmented by age, BMI, insurance |
| Learning Curve Analysis | Generalisation assessment | Training vs validation AUC |

---

## 📁 Project Structure

```
project2_medical_ai/
│
├── data/
│   ├── generate_medical_data.py  ← Synthetic clinical data generator
│   ├── diabetes_risk.csv         ← 2,000 patient records (auto-generated)
│   └── readmission.csv           ← 1,500 patient records (auto-generated)
│
├── analysis.py                   ← MAIN FILE — full pipeline
│
├── outputs/                      ← All visualisations (auto-created)
│   ├── 01_diabetes_prediction.png
│   ├── 02_readmission_prediction.png
│   ├── 03_population_health_dashboard.png
│   └── 04_learning_curves.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

```bash
git clone https://github.com/ruthghaife/medical-ai-decision-support.git
cd medical-ai-decision-support/project2_medical_ai

pip install -r requirements.txt

python data/generate_medical_data.py
python analysis.py
```

---

## 📊 Key Results

**Diabetes Prediction:**
- Random Forest: AUC ~0.87 | Most important features: Glucose, BMI, Diabetes Pedigree Function
- All 6 models benchmarked: RF, GB, LR, SVM, KNN, AdaBoost

**Readmission Prediction:**
- Gradient Boosting AUC ~0.82
- Key drivers: Length of stay, # previous admissions, # diagnoses
- Risk stratification: Very Low → Very High bands with actual calibration check

---

## 🛠️ Tech Stack

```
Python 3.x · Scikit-learn · Pandas · NumPy · Matplotlib · Seaborn
```

---

## 📬 Contact

**Ghaife Mabu Ruth**  
ruthghaifemaburuth@gmail.com | +91 9501385794  
🇨🇲 Cameroon → 🇮🇳 GNA University, India → 🇹🇼 Taiwan (target)
