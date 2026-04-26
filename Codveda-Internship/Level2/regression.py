import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Step 1: Load dataset
df = pd.read_csv("dataset.csv")

# Step 2: Select only numeric columns
df = df.select_dtypes(include=['number'])

# Step 3: Remove missing values
df = df.dropna()

# Step 4: Select features (X) and target (y)
# Example: Predict Fare using Age
X = df[['Age']]
y = df['Fare']

# Step 5: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 6: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 7: Evaluate model
score = model.score(X_test, y_test)

print("Model Accuracy (R² Score):", score)
