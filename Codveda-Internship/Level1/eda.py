import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("dataset.csv")

# ----------- 1. Summary Statistics -----------
print("Summary Statistics:")
print(df.describe())

# ----------- 2. Histogram -----------
df.hist(figsize=(10,8))
plt.suptitle("Histogram of Dataset")
plt.show()

# ----------- 3. Correlation Heatmap -----------
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()

# ----------- 4. Scatter Plot -----------
# Example: Age vs Fare (works well for Titanic dataset)
plt.scatter(df['Age'], df['Fare'])
plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("Age vs Fare")
plt.show()
