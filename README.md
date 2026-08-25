# 🚢 Titanic Survival Prediction

**Capstone Mini-Project — Assignment 7 | NAVTTC Prime Minister's Hunarmand Pakistan Program**
Course: Artificial Intelligence (Machine Learning & Deep Learning)

A complete end-to-end machine learning project that predicts whether a Titanic passenger
would have survived, based on features like class, sex, age, fare, and family size —
wrapped in an interactive Streamlit web app.

🔗 **Live App:** [Add your Streamlit Cloud link here after deployment]

## 📌 Problem Statement

Given a passenger's demographic and ticket information, predict their probability of
survival (binary classification: Survived / Did not survive).

## 📊 Dataset

- Source: [seaborn-data Titanic dataset](https://github.com/mwaskom/seaborn-data) — a cleaned mirror of the classic Kaggle Titanic dataset (891 passenger records).
- Features used: `pclass`, `sex`, `age`, `sibsp`, `parch`, `fare`, `embarked` (+ engineered `family_size`, `is_alone`).
- Target: `survived` (0 = No, 1 = Yes).

## 🧠 Approach

1. **EDA** — explored survival patterns across class, sex, age, and fare; visualized correlations.
2. **Preprocessing** — imputed missing `age`/`embarked`, engineered `family_size` and `is_alone`, encoded categoricals, scaled features.
3. **Modeling** — trained and compared Logistic Regression and Random Forest classifiers.
4. **Evaluation** — Accuracy, Precision, Recall, F1-score, ROC-AUC, and 5-fold cross-validation.
5. **Deployment** — best model (Random Forest, ~82% accuracy) served through a Streamlit web app.

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.80 | 0.78 | 0.68 | 0.73 | 0.85 |
| **Random Forest (selected)** | **0.82** | **0.86** | 0.62 | 0.72 | 0.84 |

Top predictive features: `sex`, `fare`, `pclass`.

## 🗂️ Repository Structure

```
├── Assignment7_YourName.ipynb   # Full notebook: EDA, preprocessing, training, evaluation
├── train_model.py               # Standalone script to reproduce model training
├── app.py                       # Streamlit web app
├── titanic.csv                  # Dataset
├── titanic_model.pkl            # Trained Random Forest model
├── titanic_scaler.pkl           # Fitted StandardScaler
├── titanic_features.pkl         # Feature order used by the model
├── requirements.txt             # Python dependencies
└── README.md
```

## 🚀 Running Locally

```bash
git clone https://github.com/<your-username>/titanic-survival-prediction.git
cd titanic-survival-prediction
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deployment

Deployed on **Streamlit Community Cloud**: connect this GitHub repo, set `app.py` as
the entry point, and deploy.

## 🛠️ Tools & Technologies

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Streamlit, Jupyter Notebook.

## ✍️ Author

Built as part of the NAVTTC "Skills for All" AI/ML course, Assignment 7 Capstone Project.
