from django.db import models

class TrainingRun(models.Model):
    timestamp = models.DateTimeField(auto_now_add=True)
    num_datos = models.IntegerField()
    f1_score = models.FloatField()
    model_path = models.CharField(max_length=255) # Ruta al modelo guardado
    tree_image_path = models.CharField(max_length=255) # Ruta a la imagen del árbol
    boundary_image_path = models.CharField(max_length=255) # Ruta al gráfico de decisión