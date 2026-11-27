from django.db import models


class RiwayatPrediksi(models.Model):
    waktu = models.DateTimeField(auto_now_add=True)
    pregnancies = models.FloatField()
    glucose = models.FloatField()
    blood_pressure = models.FloatField()
    skin_thickness = models.FloatField()
    insulin = models.FloatField()
    bmi = models.FloatField()
    dpf = models.FloatField()
    age = models.FloatField()
    hasil = models.CharField(max_length=50)
    probabilitas = models.FloatField()

    class Meta:
        ordering = ["-waktu"]

    def __str__(self):
        return f"{self.hasil} ({self.probabilitas}%) - Glucose: {self.glucose}"