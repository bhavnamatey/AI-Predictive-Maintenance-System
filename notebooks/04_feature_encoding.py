
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Remove unnecessary and leakage columns
df = df.drop(columns=[
    "UDI", "Product ID",
    "TWF", "HDF", "PWF", "OSF", "RNF"
])

# Separate features and target
X = df.drop("Machine failure", axis=1)
y = df["Machine failure"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Identify categorical and numerical columns
categorical_features = ["Type"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# Create encoder
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# Fit on training data and transform both datasets
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

# Display results
print("Original Training Shape:", X_train.shape)
print("Encoded Training Shape:", X_train_encoded.shape)

print("\nOriginal Testing Shape:", X_test.shape)
print("Encoded Testing Shape:", X_test_encoded.shape)

print("\nEncoding Completed Successfully!")
