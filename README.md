# 💳 Credit Scoring Prediction System

A beginner-friendly, internship-ready **Machine Learning project** that predicts credit risk (Good / Bad) from an applicant's financial profile.

---

## 🚀 Features
- ✅ Synthetic realistic dataset (2000 samples, 9 features)
- ✅ Data preprocessing: missing values, scaling, train-test split
- ✅ Feature engineering: Debt-to-Income, Loan-to-Income ratios
- ✅ Three ML models: Logistic Regression, Decision Tree, Random Forest
- ✅ Full evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
- ✅ Beautiful dark-theme Streamlit dashboard
- ✅ Live prediction with probability gauge

---

## 📁 Project Structure
```
Credit-Scoring-Project/
├── data/
│   ├── credit_data.csv        # Raw dataset
│   └── processed_data.csv     # Cleaned dataset
├── models/
│   ├── best_model.pkl         # Best performing model
│   ├── scaler.pkl             # StandardScaler
│   ├── results.json           # All model metrics
│   ├── confusion_matrix.png
│   └── feature_importance.png
├── app.py                     # Streamlit UI
├── train_model.py             # Training pipeline
├── preprocess.py              # Data cleaning & feature engineering
├── generate_data.py           # Synthetic dataset generator
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone / download the project
cd Credit-Scoring-Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data & train models (one-time)
python train_model.py

# 4. Launch the app
streamlit run app.py
```

---

## 📊 Algorithms Used
| Model | Notes |
|---|---|
| Logistic Regression | Fast, interpretable baseline |
| Decision Tree | Visual, rule-based splits |
| Random Forest | Ensemble — usually best accuracy |

---

## 📐 Features
| Feature | Description |
|---|---|
| age | Applicant age |
| income | Annual income ($) |
| loan_amount | Requested loan ($) |
| existing_debts | Current outstanding debts ($) |
| credit_history | 0=Poor, 1=Fair, 2=Good |
| payment_history | 0=Poor, 1=Fair, 2=Good |
| credit_utilization | % of credit limit used |
| debt_to_income | Debts ÷ Income (engineered) |
| loan_to_income | Loan ÷ Income (engineered) |

---

## 🖥️ UI Pages
1. **Overview** – KPIs and model comparison bar chart
2. **Data Analysis** – histograms, heatmap, violin plots, scatter
3. **Model Performance** – metrics table, confusion matrix, radar chart
4. **Predict** – live form → result card + probability gauge

---

*Built with Python · Scikit-learn · Streamlit · Plotly · Seaborn*
