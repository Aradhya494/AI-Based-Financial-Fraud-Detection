# 🔐 AI-Based Financial Fraud Detection System

## 📌 About the Project
The AI-Based Financial Fraud Detection System is a Machine Learning project designed to identify potentially fraudulent financial transactions.

It uses a Random Forest Classifier to classify transactions as Normal or Fraudulent and provides fraud risk scores through an interactive Streamlit dashboard.

## ✨ Features
- Detect fraudulent financial transactions.
- Predict fraud risk scores.
- Upload transaction data through CSV files.
- Interactive dashboard using Streamlit.
- Visualize normal and fraudulent transactions.
- View suspicious transaction alerts.
- Download prediction results as a CSV file.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 📂 Project Structure
```text
AI-Based-Financial-Fraud-Detection/
│
├── dataset/
│   └── creditcard.csv
│
├── models/
│   └── fraud_model.pkl
│
├── main.py
├── fraud_model.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## 📊 Dataset
Credit Card Fraud Detection Dataset from Kaggle.

Dataset Link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download the dataset and place `creditcard.csv` inside the `dataset` folder.

## ⚙️ Installation and Setup

**1. Clone the repository**
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Train the Machine Learning model**
```bash
python fraud_model.py
```

**4. Run the Streamlit dashboard**
```bash
streamlit run app.py
```

## 🤖 Machine Learning Model
Random Forest Classifier is used to identify potentially fraudulent transactions.

## 👩‍💻 Author
Aradhya Rajhans

B.Tech Computer Science Engineering
