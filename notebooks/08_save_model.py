
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Step 1: Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Step 2: Remove unnecessary columns
df = df.drop(columns=[
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])

# Step 3: Separate input and output
X = df.drop("Machine failure", axis=1)
y = df["Machine failure"]

# Step 4: Identify columns
categorical_features = ["Type"]

numerical_features = [
    col for col in X.columns
    if col not in categorical_features
]

# Step 5: Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# Step 6: Create Random Forest model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    ))
])

# Step 7: Train model
model.fit(X, y)

# Step 8: Save model
joblib.dump(
    model,
    "models/predictive_maintenance_model.pkl"
)

print("Model saved successfully!")
