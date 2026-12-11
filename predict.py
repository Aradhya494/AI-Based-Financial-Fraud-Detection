
import pandas as pd
import joblib

# Load trained model
model = joblib.load("models/fraud_model.pkl")

# Load transaction dataset
data = pd.read_csv("dataset/creditcard.csv")

# Select one transaction
transaction = data.drop("Class", axis=1).iloc[[541]]

# Predict transaction
prediction = model.predict(transaction)

if prediction[0] == 1:
    print("ALERT! Fraudulent Transaction Detected!")
else:
    print("Transaction is Normal.")

# Display fraud probability
probability = model.predict_proba(transaction)[0][1]

print("Fraud Risk:", round(probability * 100, 2), "%")
