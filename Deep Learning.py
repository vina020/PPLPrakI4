# Import Library
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from imblearn.over_sampling import SMOTE
from scipy.stats import zscore

# Load Dataset Asli
data = pd.read_excel('BlaBla.xlsx')

# Tampilkan kolom untuk verifikasi
print("Kolom-kolom yang tersedia dalam data:")
print(data.columns)

# Konversi UMUR_TAHUN ke numerik lalu encoding
data['UMUR_TAHUN'] = pd.to_numeric(data['UMUR_TAHUN'], errors='coerce')

def encode_umur(u):
    if u <= 20:
        return 1
    elif 21 <= u <= 30:
        return 2
    elif 31 <= u <= 40:
        return 3
    elif 41 <= u <= 50:
        return 4
    else:
        return 5

data['UMUR_TAHUN'] = data['UMUR_TAHUN'].apply(encode_umur)

# Cek Missing Value
print("Missing Values:\n", data.isnull().sum())

# Tangani Missing Value dengan median
data.fillna(data.median(numeric_only=True), inplace=True)
print("\nMissing value setelah diisi:\n", data.isnull().sum())

# Cek dan Tampilkan Boxplot untuk Outlier
plt.figure(figsize=(10,5))
sns.boxplot(data=data.drop(columns='N'))
plt.title("Boxplot Fitur")
plt.show()

# Tangani Outlier dengan mengganti
# Gunakan metode IQR: Q1, Q3, dan batas bawah/atas
for col in data.columns:
    if col not in ['A', 'N']:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        batas_bawah = Q1 - 1.5 * IQR
        batas_atas = Q3 + 1.5 * IQR

        # Ganti outlier dengan median
        mean = data[col].mean()
        data[col] = np.where((data[col] < batas_bawah) | (data[col] > batas_atas), mean, data[col])

# Pisahkan fitur dan label (gunakan nama kolom yang benar)
X = data[['UMUR_TAHUN', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M']]
y = data['N']

# Normalisasi fitur
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Cek distribusi label
print("\nDistribusi label sebelum balancing:\n", y.value_counts())

# Split data: 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Bangun Model Deep Learning
model = Sequential()
model.add(Dense(64, input_dim=X.shape[1], activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# Compile Model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train Model
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=8,
    validation_split=0.1,
    verbose=1
)

# Evaluasi Model
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\n Akurasi di data uji: {accuracy * 100:.2f}%")

# Prediksi
y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype("int32")

# Confusion Matrix dan Laporan Klasifikasi
cm = confusion_matrix(y_test, y_pred_classes)
print("\nConfusion Matrix:\n", cm)

print("\nClassification Report:\n", classification_report(y_test, y_pred_classes))

# Visualisasi Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
