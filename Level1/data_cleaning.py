import pandas as pd

# Step 1: Load dataset
df = pd.read_csv("dataset.csv")

# Step 2: Show first 5 rows
print("Original Data:")
print(df.head())

# Step 3: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 4: Fill missing values
df = df.ffill()

# Step 5: Remove duplicates
df.drop_duplicates(inplace=True)

# Step 6: Final cleaned data
print("\nCleaned Data:")
print(df.head())
