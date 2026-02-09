import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import load_sample_image
import matplotlib.pyplot as plt
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Örnek bir görüntü yükle
china = load_sample_image("china.jpg")
data = china / 255.0  # Normalizasyon

# Resmi göster
plt.figure(figsize=(6, 6))
plt.imshow(data)
plt.title('Örnek Görüntü')
plt.axis('off')
plt.show()

# Resmi yeniden şekillendir (üç kanalı birleştir)
pixels = data.reshape((-1, 3))

# KMeans modelini oluştur
kmeans = KMeans(n_clusters=5)
kmeans.fit(pixels)

# Etiketleri ve merkezleri al
labels = kmeans.labels_
centers = kmeans.cluster_centers_

# Her pikselin etiketini al
segmented_image_kmeans = centers[labels].reshape(data.shape)

# LVQ benzeri bir kümeleme işlemi uygula
class LVQ:
    def __init__(self, n_clusters):
        self.n_clusters = n_clusters

    def fit(self, data):
        self.centers = data[np.random.choice(len(data), self.n_clusters, replace=False)]

    def predict(self, data):
        labels = np.argmin(np.linalg.norm(data[:, np.newaxis] - self.centers, axis=2), axis=1)
        return self.centers[labels]

# LVQ modelini oluştur ve eğit
lvq = LVQ(n_clusters=5)
lvq.fit(pixels)
segmented_image_lvq = lvq.predict(pixels).reshape(data.shape)

# Orjinal, k-means ve LVQ sonuçlarını görselleştir
plt.figure(figsize=(18, 6))

plt.subplot(1, 3, 1)
plt.imshow(data)
plt.title('Orjinal Görüntü')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(segmented_image_kmeans)
plt.title('K-Means Kümeleme Sonucu')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(segmented_image_lvq)
plt.title('LVQ Benzeri Kümeleme Sonucu')
plt.axis('off')

plt.show()

"""
Bu kod, verilen bir örnek görüntü üzerinde iki farklı kümeleme yöntemi olan K-Means ve LVQ (Learning Vector Quantization) benzeri özel bir kümeleme algoritması kullanarak renk kümeleme işlemi gerçekleştiriyor. Şimdi her iki yöntemin sonuçlarını anlamaya çalışalım:

Orjinal Görüntü:

İlk olarak, orijinal renkli görüntüyü gösterir. Bu, başlangıçtaki görüntünün nasıl olduğunu temsil eder.
K-Means Kümeleme Sonucu:

K-Means algoritması kullanılarak görüntüdeki pikseller belirli bir sayıda küme (renk grubu) içine atanır. Her kümenin merkezi, o kümenin temsil ettiği renktir. Bu yöntemle, görüntüdeki renkleri belirli sayıda küme içinde gruplayarak basitleştirir.
LVQ Benzeri Kümeleme Sonucu:

LVQ benzeri özel bir kümeleme algoritması kullanarak görüntüdeki pikselleri gruplar. Her piksel, en yakın küme merkezine atanır ve bu küme merkezine ait renk değeriyle değiştirilir. LVQ'nun amacı, benzer özelliklere sahip pikselleri bir araya getirerek görüntüyü kümelemektir.
Kodun sonuçlarına baktığımızda, üç farklı görüntü elde ediyoruz:

Orjinal Görüntü: Başlangıçtaki renkli görüntü.
K-Means Kümeleme Sonucu: K-Means algoritması kullanılarak renklerin basitleştirilmiş bir versiyonu.
LVQ Benzeri Kümeleme Sonucu: LVQ benzeri özel bir kümeleme algoritması kullanılarak renklerin basitleştirilmiş bir versiyonu.
Bu işlem, görüntüdeki renkleri daha az sayıda renk grubuna indirgeyerek basitleştirme işlevini gerçekleştirir. Kullanılan algoritmaların farklılıkları, kümeleme sonuçlarının da farklı olmasına neden olabilir.
"""
