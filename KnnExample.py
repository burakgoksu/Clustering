#Bu örnek, ünlü Iris veri setini kullanarak bir KNN modeli oluşturur ve test verilerini kullanarak sınıflandırma yapar.
# n_neighbors parametresi, en yakın komşu sayısını belirler.

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

# Örnek veri setini yükle
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=0.2, random_state=42)

# KNN modelini oluştur
knn_model = KNeighborsClassifier(n_neighbors=3)

# Modeli eğit
knn_model.fit(X_train, y_train)

# Test verilerini kullanarak tahmin yap
y_pred = knn_model.predict(X_test)

# Doğruluk değerini hesapla
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
