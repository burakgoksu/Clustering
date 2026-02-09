import numpy as np
from minisom import MiniSom
from sklearn.datasets import load_sample_image
import matplotlib.pyplot as plt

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

# SOM modelini oluştur
som_shape = (16, 16)  # SOM haritasının boyutu
som = MiniSom(som_shape[0], som_shape[1], pixels.shape[1], sigma=0.5, learning_rate=0.01)
som.random_weights_init(pixels)
som.train_random(pixels, 1000, verbose=True)

# Her pikselin en yakın SOM ünitesini bul
winners = np.array([som.winner(p) for p in pixels])

# Her pikselin en yakın SOM ünitesinin renk değerini al
segmented_image_som = som._weights[winners[:, 0], winners[:, 1]]

# Orjinal ve SOM sonuçlarını görselleştir
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.imshow(data)
plt.title('Orjinal Görüntü')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(segmented_image_som.reshape(data.shape))
plt.title('SOM Kümeleme Sonucu')
plt.axis('off')

plt.show()
