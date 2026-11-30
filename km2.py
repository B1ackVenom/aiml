import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load Iris features without labels (unsupervised learning)
iris = load_iris()
X = iris.data
print("Dataset shape:", X.shape)

# Standardize features so each has mean 0 and variance 1
X_scaled = StandardScaler().fit_transform(X)

# Apply K-Means clustering with K=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

print("Cluster labels:\n", clusters)
print("Cluster sizes:", np.bincount(clusters))
print(f"Inertia: {kmeans.inertia_:.4f}")

# Reduce 4D features to 2D using PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Explained Variance:", pca.explained_variance_ratio_)
print("Total Variance:", pca.explained_variance_ratio_.sum())

# Plot clusters in 2D PCA space
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="viridis", edgecolor="k")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering on Iris Dataset (PCA 2D)")
plt.grid(True)
plt.show()
