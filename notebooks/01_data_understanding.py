import pandas as pd 
df=pd.read_csv("data/ai4i2020.csv")

# head 
print("first 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Machine failure count
print("\nMachine Failure Count:")
print(df["Machine failure"].value_counts())


