#Bu örnekte, minisom kütüphanesini kullanarak bir SOM modeli oluşturup eğiteceğiz.
# Bu örnekte, öğrenme süreci boyunca renkleri bir harita üzerinde düzenlemeye çalışacağız.

from minisom import MiniSom
import numpy as np
import matplotlib.pyplot as plt

# Veri seti oluştur (örneğin, renkler)
data = np.random.random((100, 3))  # 100 adet rastgele renk

# SOM modelini oluştur
som = MiniSom(5, 5, 3, sigma=0.3, learning_rate=0.5)
som.random_weights_init(data)
som.train_random(data, 1000)

# SOM çıktılarını al
som_output = np.array([som.winner(x) for x in data])

# SOM çıktılarını görselleştir
plt.figure(figsize=(8, 8))
for i, (x, y) in enumerate(som_output):
    plt.text(x, y, str(i + 1), color='black', ha='center', va='center')
plt.scatter(som_output[:, 0]+0.5, som_output[:, 1]+0.5, c=data, marker='o', cmap='viridis')
plt.show()
