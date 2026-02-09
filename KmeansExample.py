#Bu örnek, üç küme içeren bir yapay veri seti oluşturur ve K-Means algoritması kullanarak veriyi kümelere ayırır.
# n_clusters parametresi, küme sayısını belirler.

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Set the number of cores you want to use (e.g., 4)

# Örnek veri seti oluştur
X, y = make_blobs(n_samples=300, centers=3, random_state=42)

# K-Means modelini oluştur
kmeans_model = KMeans(n_clusters=3)

# Modeli eğit
kmeans_model.fit(X)

# Küme merkezlerini ve küme etiketlerini al
centers = kmeans_model.cluster_centers_
labels = kmeans_model.labels_

# Veri noktalarını ve küme merkezlerini görselleştir
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.scatter(centers[:, 0], centers[:, 1], marker='X', s=200, color='red')
plt.show()
