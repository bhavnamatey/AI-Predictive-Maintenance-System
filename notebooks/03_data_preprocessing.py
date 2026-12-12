
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Remove unnecessary and leakage columns
df = df.drop(columns=[
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])

# Separate input features and target
X = df.drop("Machine failure", axis=1)
y = df["Machine failure"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display results
print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nTraining Failure Distribution:")
print(y_train.value_counts())

print("\nTesting Failure Distribution:")
print(y_test.value_counts())

print("\nFeatures:")
print(X.columns.tolist())
