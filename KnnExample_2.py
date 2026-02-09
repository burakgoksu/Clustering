
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"  # Set the number of cores you want to use (e.g., 4)

data = pd.read_csv("data_knn.csv")

data.drop(["id", "Unnamed: 32"], axis=1, inplace=True)
data.tail()
# malignant = M  kotu huylu tumor
# benign = B     iyi huylu tumor

# %%
M = data[data.diagnosis == "M"]
B = data[data.diagnosis == "B"]
# scatter plot
plt.scatter(M.radius_mean, M.texture_mean, color="red", label="kotu", alpha=0.3)
plt.scatter(B.radius_mean, B.texture_mean, color="green", label="iyi", alpha=0.3)
plt.xlabel("radius_mean")
plt.ylabel("texture_mean")
plt.legend()
plt.show()

# %%
data.diagnosis = [1 if each == "M" else 0 for each in data.diagnosis]
y = data.diagnosis.values
x_data = data.drop(["diagnosis"], axis=1)

# %%
# normalization
x = (x_data - np.min(x_data)) / (np.max(x_data) - np.min(x_data))

# %%
# train test split
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=1)
# %%
# knn model
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=3)  # n_neighbors = k
knn.fit(x_train, y_train)
prediction = knn.predict(x_test)
print(" {} nn score: {} ".format(3, knn.score(x_test, y_test)))

# %%
# find k value
score_list = []
for each in range(1, 15):
    knn2 = KNeighborsClassifier(n_neighbors=each)
    knn2.fit(x_train, y_train)
    score_list.append(knn2.score(x_test, y_test))

plt.plot(range(1, 15), score_list)
plt.xlabel("k values")
plt.ylabel("accuracy")
plt.show()


"""

Bu kod, meme kanseri tarama veri seti üzerinde K-Nearest Neighbors (KNN) algoritması kullanılarak bir sınıflandırma modeli oluşturmayı ve bu modelin performansını değerlendirmeyi amaçlamaktadır. İşte kodun adım adım açıklaması:

Veri Seti Okuma ve Temizleme:

Öncelikle, "data_knn.csv" adlı bir CSV dosyasından meme kanseri tarama veri seti okunur. Veri setindeki gereksiz sütunlar ("id" ve "Unnamed: 32") çıkarılır.
Veri Görselleştirme:

"radius_mean" ve "texture_mean" özelliklerini kullanarak kötü huylu (Malignant) ve iyi huylu (Benign) tümörlerin scatter plot ile görselleştirilmesi yapılır.
Veri Hazırlığı:

"diagnosis" sütunu "M" (kötü huylu) ve "B" (iyi huylu) sınıflarını içerir. Bu sınıflar, sınıflandırma modeli için hedef değişken olarak kullanılacaktır. "M" sınıfı için 1, "B" sınıfı için 0'a eşitlenir.
Veri Normalizasyonu:

Özellik değerleri normalizasyon işleminden geçirilir. Bu adım, özellik değerlerini 0 ile 1 arasında bir aralığa getirerek model performansını iyileştirmeye yardımcı olabilir.
Eğitim ve Test Seti Bölme:

Veri seti, eğitim ve test setleri olmak üzere iki parçaya ayrılır. Bu adım, modelin genelleme performansını değerlendirmek için kullanılacak bir test seti oluşturur.
KNN Modeli Oluşturma ve Eğitme:

n_neighbors=3 (komşu sayısı 3) ile bir KNN modeli oluşturulur ve eğitilir.
Model Performansının Değerlendirilmesi:

Modelin performansı, test seti üzerinde doğruluk (accuracy) skoru kullanılarak değerlendirilir. Bu skor, doğru tahmin edilen örneklerin toplam örnek sayısına oranını temsil eder.
K Değerinin Belirlenmesi:

Farklı k değerleri için KNN modelleri oluşturularak, test seti üzerindeki doğruluk skorları değerlendirilir. Bu değerlendirme sonuçları, farklı k değerlerine karşılık gelen doğruluk skorlarını gösteren bir grafikle görselleştirilir.
Bu kod, KNN algoritması ile meme kanseri tarama veri seti üzerinde sınıflandırma yapmayı amaçlamakta ve modelin performansını değerlendirmek için doğruluk skoru kullanmaktadır. Ayrıca, farklı k değerlerinin test edilerek en iyi k değerinin belirlenmesine yönelik bir analiz de yapılmıştır.

"""
