import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_wine

mlflow.set_tracking_uri("http://127.0.0.1:5000")

RUN_ID = "fd619909571b41aea9fba2b0a3b9d1fa"

try:
    print("Łączenie z MLflow i pobieranie modelu...")
    model_uri = f"runs:/{RUN_ID}/model"
    loaded_model = mlflow.sklearn.load_model(model_uri)

    data = load_wine()
    sample = data.data[0].reshape(1, -1)

    prediction = loaded_model.predict(sample)
    print(f"Wynik predykcji: {prediction}")

except Exception as e:
    print(f"Błąd: Nie udało się pobrać modelu. Sprawdź czy MLflow UI działa. Szczegóły: {e}")