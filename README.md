# 💳 Credit Card Default Prediction

A full end-to-end Machine Learning project that predicts whether a credit card customer will default on their next payment.

## 🚀 Live Demo

Run locally:
```bash
streamlit run app.py
```

## 📁 Project Structure

```
credit_card_default_project/
├── app.py                      # Streamlit web application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── data/
│   ├── Credit_Card_Default.csv     # Original dataset
│   └── Credit_Card_Cleaned.csv     # Cleaned dataset
├── models/
│   ├── best_model_rf.pkl           # Random Forest model
│   ├── gradient_boosting.pkl       # Gradient Boosting model
│   ├── logistic_regression.pkl     # Logistic Regression model
│   ├── decision_tree.pkl           # Decision Tree model
│   ├── scaler.pkl                  # StandardScaler
│   └── feature_names.pkl           # Feature name list
├── plots/
│   ├── 01_target_distribution.png
│   ├── 02_default_by_education.png
│   ├── ... (12 EDA & model plots)
│   └── 12_feature_importance.png
└── notebooks/
    └── analysis.ipynb              # Jupyter notebook (optional)
```

## 📊 Dataset

- **Source:** [UCI ML Repository — Default of Credit Card Clients](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- **Records:** 30,000 credit card clients in Taiwan (April–September 2005)
- **Target:** `DEFAULT` — whether the customer defaults next month (1=Yes, 0=No)

## 🤖 Models & Results

| Model               | Accuracy | F1 Score | ROC-AUC |
|---------------------|----------|----------|---------|
| Logistic Regression | 0.8078   | 0.3512   | 0.7247  |
| Decision Tree       | 0.8153   | 0.4585   | 0.7619  |
| Random Forest       | 0.8112   | 0.4519   | 0.7569  |
| **Gradient Boosting** | **0.8172** | **0.4550** | **0.7819** |

🏆 **Best Model: Gradient Boosting** (AUC = 0.782)

## ⚙️ Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/credit-card-default-prediction.git
cd credit-card-default-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

## 🌐 Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set **Main file path** to `app.py`
5. Click **Deploy**

## 📌 Key Features

- **5-page Streamlit app** with full navigation
- **Real-time prediction** with probability gauge
- **12 EDA visualisation plots**
- **4 ML models** with performance comparison
- **Feature importance** analysis
- **Full project report** embedded in app

## 👤 Individual Details

- **Project:** Credit Card Default Prediction
- **Dataset:** UCI Credit Card Default Dataset
- **Tools:** Python, scikit-learn, Streamlit, pandas, seaborn

## 📚 References

1. Yeh, I.C., & Lien, C.H. (2009). The comparisons of data mining techniques for predictive accuracy of probability of default of credit card clients. *Expert Systems with Applications*, 36(2), 2473-2480.
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *KDD 2016*.
