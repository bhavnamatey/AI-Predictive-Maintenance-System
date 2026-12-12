
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Basic statistical analysis
print("Statistical Summary:")
print(df.describe())

# Machine failure distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.show()

# Machine failure vs Torque
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Machine failure", y="Torque [Nm]")
plt.title("Torque vs Machine Failure")
plt.show()

# Machine failure vs Tool Wear
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="Machine failure", y="Tool wear [min]")
plt.title("Tool Wear vs Machine Failure")
plt.show()

# Correlation heatmap
plt.figure(figsize=(10, 6))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()
