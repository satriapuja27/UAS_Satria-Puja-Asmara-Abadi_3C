import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

# Sumber Dataset Resmi dari Kaggle
DATASET_URL = "https://www.kaggle.com/datasets/mragpavank/diabetes"

# 1. Membaca dataset
df = pd.read_csv("diabetes.csv")

# 2. Preprocessing: Mengganti nilai 0 yang tidak wajar secara medis dengan nilai median
kolom_medis = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]
nilai_median = {}
for kolom in kolom_medis:
  median_val = float(df[df[kolom] != 0][kolom].median())
  nilai_median[kolom] = median_val
  df[kolom] = df[kolom].replace(0, median_val)

# 3. Memisahkan fitur (X) dan label target (y)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# 4. Membagi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Melatih model Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 6. Menghitung metrik evaluasi pada data uji
y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("=== HASIL EVALUASI MODEL RANDOM FOREST ===")
print(f"Sumber Dataset : {DATASET_URL}")
print(f"Accuracy       : {akurasi * 100:.2f}%")
print(f"F1-Score       : {f1 * 100:.2f}%")
print("Confusion Matrix:")
print(cm)

# 7. Menyimpan model dan metrik evaluasi ke file .pkl
artefak_model = {
    "model": model,
    "medians": nilai_median,
    "feature_names": list(X.columns),
    "accuracy": round(akurasi * 100, 2),
    "f1_score": round(f1 * 100, 2),
    "confusion_matrix": cm.tolist(),
    "dataset_url": DATASET_URL,
}

with open("model_diabetes.pkl", "wb") as file:
  pickle.dump(artefak_model, file)

print("\nSukses! File 'model_diabetes.pkl' berhasil dibuat.")