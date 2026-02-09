#Bu örnekte, önce bir görüntü yüklenir,
# sonra KMeans algoritması kullanılarak renk kümeleme yapılır ve sonuç gösterilir.

from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Set the number of cores you want to use (e.g., 4)

# Örnek bir görüntü yükle
china = load_sample_image("china.jpg")
data = china / 255.0  # Normalizasyon

# Görüntüyü yeniden şekillendir
data = data.reshape((data.shape[0] * data.shape[1], 3))

# KMeans modelini oluştur
kmeans = KMeans(n_clusters=5)
kmeans.fit(data)

# Küme merkezlerini al
colors = kmeans.cluster_centers_

# Her pikseli en yakın küme merkezi ile değiştir
labels = kmeans.predict(data)
quantized_image = colors[labels].reshape(china.shape)

# Sonuçları göster
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.title("Original Image")
plt.imshow(china)

plt.subplot(1, 2, 2)
plt.title("K Means Quantized Image")
plt.imshow(quantized_image)

plt.show()
