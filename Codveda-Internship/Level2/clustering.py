import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Load dataset
df = pd.read_csv("dataset.csv")

# Step 2: Select numeric columns
df = df.select_dtypes(include=['number'])

# Step 3: Drop missing values
df = df.dropna()

# Step 4: Select 2 features for visualization
# Example: Age and Fare (Titanic dataset)
X = df[['Age', 'Fare']]

# Step 5: Apply K-Means
kmeans = KMeans(n_clusters=3)
df['Cluster'] = kmeans.fit_predict(X)

# Step 6: Plot clusters
plt.scatter(X['Age'], X['Fare'], c=df['Cluster'])
plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("K-Means Clustering")
plt.show()
