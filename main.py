
import pandas as pd

# Load the transaction dataset
data = pd.read_csv("dataset/creditcard.csv")

# Display first 5 transactions
print("First 5 Transactions:")
print(data.head())

# Check dataset size
print("\nDataset Shape:")
print(data.shape)

# Check fraud and normal transactions
print("\nTransaction Distribution:")
print(data["Class"].value_counts())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum().sum())
