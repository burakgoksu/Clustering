import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import accuracy_score
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# Veri setini oluştur
X, y = make_classification(n_samples=1000, n_features=10, n_classes=2, random_state=42)

# Veriyi eğitim ve test setlerine ayır
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Veriyi standartlaştır
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# LVQ Modelini Oluştur
model = Sequential()
model.add(Dense(10, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Modeli derle
model.compile(loss='binary_crossentropy', optimizer=Adam(learning_rate=0.001), metrics=['accuracy'])

# Modeli eğit
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_test, y_test))

# Test seti üzerinde modelin performansını değerlendir
y_pred_proba = model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int)  # Eşik değeri 0.5 olarak kullanıldı, uygun eşik değerini seçebilirsiniz

accuracy = accuracy_score(y_test, y_pred)
print(f'Test Accuracy: {accuracy}')
