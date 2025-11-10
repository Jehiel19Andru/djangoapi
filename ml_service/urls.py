from django.urls import path
from .views import TrainModelView

urlpatterns = [
    # Esta URL recibirá las peticiones POST del frontend
    path("train/", TrainModelView.as_view(), name="train_model"),
]
