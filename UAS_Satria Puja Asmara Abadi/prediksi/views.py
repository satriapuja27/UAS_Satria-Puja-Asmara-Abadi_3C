import os
import pickle
import pandas as pd
from django.conf import settings
from django.shortcuts import redirect, render
from .models import RiwayatPrediksi

# Memuat file model_diabetes.pkl yang sudah dilatih
MODEL_PATH = os.path.join(settings.BASE_DIR, "model_diabetes.pkl")
with open(MODEL_PATH, "rb") as file:
    artefak = pickle.load(file)

model = artefak["model"]
medians = artefak["medians"]
feature_names = artefak["feature_names"]
cm = artefak["confusion_matrix"]

# Label bahasa Indonesia yang mudah dibaca saat demo
LABEL_FITUR = {
    "Glucose": "Kadar Glukosa (Glucose)",
    "BMI": "Indeks Massa Tubuh (BMI)",
    "DiabetesPedigreeFunction": "Riwayat Keturunan (DPF)",
    "Age": "Usia Pasien (Age)",
    "Insulin": "Kadar Insulin",
    "BloodPressure": "Tekanan Darah (Blood Pressure)",
    "Pregnancies": "Riwayat Kehamilan (Pregnancies)",
    "SkinThickness": "Ketebalan Lipatan Kulit",
}

# Menghitung persentase bobot pengaruh setiap fitur
importances = model.feature_importances_
feature_importances = sorted(
    [
        {
            "nama": LABEL_FITUR.get(nama, nama),
            "persen": round(float(nilai) * 100, 2),
        }
        for nama, nilai in zip(feature_names, importances)
    ],
    key=lambda x: x["persen"],
    reverse=True,
)


def index(request):
    context = {
        "accuracy": artefak["accuracy"],
        "f1_score": artefak["f1_score"],
        "dataset_url": artefak["dataset_url"],
        "tn": cm[0][0],
        "fp": cm[0][1],
        "fn": cm[1][0],
        "tp": cm[1][1],
        "feature_importances": feature_importances,
    }

    if request.method == "POST":
        if "hapus_riwayat" in request.POST:
            RiwayatPrediksi.objects.all().delete()
            return redirect("index")

        input_user = {
            "Pregnancies": float(request.POST.get("Pregnancies", 0)),
            "Glucose": float(request.POST.get("Glucose", 0)),
            "BloodPressure": float(request.POST.get("BloodPressure", 0)),
            "SkinThickness": float(request.POST.get("SkinThickness", 0)),
            "Insulin": float(request.POST.get("Insulin", 0)),
            "BMI": float(request.POST.get("BMI", 0)),
            "DiabetesPedigreeFunction": float(
                request.POST.get("DiabetesPedigreeFunction", 0)
            ),
            "Age": float(request.POST.get("Age", 0)),
        }

        context["input_user"] = input_user

        # Mengganti nilai 0 tidak wajar dengan nilai median hasil pelatihan
        data_siap = input_user.copy()
        for kolom, nilai_median in medians.items():
            if data_siap[kolom] == 0:
                data_siap[kolom] = nilai_median

        # Prediksi menggunakan model Random Forest
        df_input = pd.DataFrame([data_siap], columns=feature_names)
        prediksi = model.predict(df_input)[0]
        probabilitas = model.predict_proba(df_input)[0]

        if prediksi == 1:
            hasil_teks = "POSITIF (Berisiko Diabetes)"
            status_risiko = "tinggi"
            nilai_prob = round(probabilitas[1] * 100, 2)
        else:
            hasil_teks = "NEGATIF (Tidak Terindikasi Diabetes)"
            status_risiko = "rendah"
            nilai_prob = round(probabilitas[0] * 100, 2)

        context["hasil"] = hasil_teks
        context["status_risiko"] = status_risiko
        context["probabilitas"] = nilai_prob

        # Simpan ke database SQLite
        RiwayatPrediksi.objects.create(
            pregnancies=input_user["Pregnancies"],
            glucose=input_user["Glucose"],
            blood_pressure=input_user["BloodPressure"],
            skin_thickness=input_user["SkinThickness"],
            insulin=input_user["Insulin"],
            bmi=input_user["BMI"],
            dpf=input_user["DiabetesPedigreeFunction"],
            age=input_user["Age"],
            hasil=hasil_teks,
            probabilitas=nilai_prob,
        )

    context["riwayat_list"] = RiwayatPrediksi.objects.all()[:10]
    return render(request, "prediksi/index.html", context)