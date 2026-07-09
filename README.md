# 🏦 Predictive Modeling and Risk Scoring for Bank Customer Churn

> **Unified Mentor Internship Project** · Amity University Noida (MCA)  
> European Central Bank Dataset · 2025

A machine learning–powered churn intelligence system that predicts which bank customers are likely to leave — enabling proactive, targeted retention campaigns before attrition occurs.

## 📋 Project Overview

Traditional churn analysis tells you *why* customers left — after the fact. This project builds a **predictive churn intelligence system** that assigns each customer a real-time churn probability score *before* they leave.

| | |
|---|---|
| **Dataset** | 10,000 European bank customers |
| **Target** | `Exited` (1 = churned, 0 = retained) |
| **Churn Rate** | 20.4% |
| **Best Model** | Gradient Boosting |
| **ROC-AUC** | 0.8679 |
| **Accuracy** | 87.05% |

---

## 🖥️ Dashboard Features

The Streamlit app has **5 interactive modules**:

### 📊 Overview & EDA
- Churn rate by geography, age, and product count
- Balance distribution for churned vs retained customers
- Feature correlation heatmap with churn target

### 🤖 Model Performance
- Side-by-side comparison of 4 ML models
- ROC curve for the production Gradient Boosting model
- Confusion matrix with precision/recall breakdown

### 🎯 Risk Calculator
- Input any customer's profile
- Get an instant churn probability score (0–100%) on a gauge chart
- Risk tier badge: 🟢 Low / 🟡 Medium / 🔴 High
- Personalised retention recommendations per customer

### 🔍 Feature Insights
- Ranked feature importance from the Gradient Boosting model
- Active vs inactive member churn breakdown
- Gender and geography churn charts

### 🔬 What-If Simulator
- Adjust product count and engagement to simulate retention interventions
- See live probability changes across age sweep
- Optimal product count card with minimum risk

---

## 📊 Model Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 80.60% | 57.04% | 18.92% | 0.2841 | 0.7734 |
| Decision Tree | 78.35% | 46.99% | 49.88% | 0.4839 | 0.6775 |
| Random Forest | 86.50% | 77.73% | 47.17% | 0.5872 | 0.8476 |
| **Gradient Boosting** ✅ | **87.05%** | **79.13%** | **49.39%** | **0.6082** | **0.8679** |

**Gradient Boosting** was selected as the production model — best F1-Score and ROC-AUC across all four classifiers.

---

## 🔑 Key Findings

| Driver | Importance | Insight |
|---|---|---|
| Age | 38.7% | Customers aged 40–60 churn the most |
| NumOfProducts | 28.8% | 3–4 products = near-certain churn |
| Engagement × Products | 6.8% | Active members with products are loyal |
| Balance | 6.2% | High-balance customers seek better rates |
| IsActiveMember | 5.6% | Inactive members churn at 2× the rate |
| Geography_Germany | 5.4% | Germany has 32% churn vs 16% elsewhere |

---

## 🛠️ Feature Engineering

Four interaction features were derived from the raw dataset:

| Feature | Formula | Rationale |
|---|---|---|
| `Balance_Salary_Ratio` | Balance / (Salary + 1) | Relative wealth concentration |
| `Product_Density` | NumOfProducts / (Tenure + 1) | Product uptake rate per year |
| `Engagement_Product` | IsActiveMember × NumOfProducts | Engagement × product breadth |
| `Age_Tenure` | Age × Tenure | Lifecycle-loyalty joint effect |

---

## 📁 Project Structure

```
📦 bank-churn-prediction/
 ┣ 📄 app.py                  # Streamlit dashboard (main entry point)
 ┣ 📄 European_Bank.csv       # Dataset (10,000 records)
 ┣ 📄 requirements.txt        # Python dependencies
 ┗ 📄 README.md               # This file
```

---

## ⚙️ Local Setup

### Prerequisites
- Python 3.9 or above
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/bank-churn-prediction.git
cd bank-churn-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Make sure the dataset is in the same folder as app.py
#    European_Bank.csv should be at the root level

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## ☁️ Deploying to Streamlit Cloud

1. **Push your code to GitHub** — make sure these files are in the root of your repo:
   - `app.py`
   - `European_Bank.csv`
   - `requirements.txt`
   - `README.md`

2. **Go to** [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub

3. Click **"New app"** → select your repository → set:
   - **Branch:** `main`
   - **Main file path:** `app.py`

4. Click **Deploy** — Streamlit Cloud installs dependencies automatically from `requirements.txt`

5. Copy the live URL and update the badge at the top of this README

> ⚠️ Note: The dataset (`European_Bank.csv`) must be committed to your GitHub repo for the deployed app to load it. Do not add it to `.gitignore`.

---

## 📦 Dependencies

```
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=1.7.0
plotly>=5.15.0
```

---

## 📄 Deliverables

| Deliverable | Description |
|---|---|
| `app.py` | Streamlit dashboard with 5 interactive modules |
| `IEEE_Research_Paper_Bank_Churn.docx` | Full IEEE-format research paper |
| `Executive_Summary_Bank_Churn.docx` | Government-facing executive summary |

---

## 👩‍💻 Author

**Tanya**  
MCA Programme · Department of Computer Applications  
Amity University Noida  

---

## 📜 License

This project was developed as part of the **Unified Mentor Internship Programme** (2025).  
Dataset sourced from the European Central Bank context for academic use.
