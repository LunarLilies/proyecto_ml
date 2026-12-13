"""
Pruebas automáticas. Se ejecutan con:  pytest -v
GitHub Actions las corre solas cada vez que se sube un cambio (.github/workflows/ci.yml).

Además de revisar que el código funcione, hacen de "control de calidad": si alguien
reentrena y el modelo sale peor, más lento o más pesado, la prueba falla y el cambio
no se acepta.
"""
import io
import os
import time

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.model_selection import train_test_split

import app as api
import utils

# Mínimos que tiene que cumplir un modelo para pasar a producción (ver notebook 03)
FRUTAS_EXACTITUD_MINIMA = 0.70     # en las 60 fotos de muestras_prueba.npz (fondos nunca vistos)
FRUTAS_LATENCIA_MAXIMA_MS = 20
FRUTAS_TAMANO_MAXIMO_KB = 1024
TITANIC_EXACTITUD_MINIMA = 0.80
TITANIC_SOBREAJUSTE_MAXIMO = 0.05  # diferencia máxima entre entrenamiento y prueba


@pytest.fixture()
def cliente(tmp_path, monkeypatch):
    # Las predicciones de prueba se anotan en una carpeta temporal, no en el registro real
    monkeypatch.setattr(api, "REGISTRO", str(tmp_path / "predicciones.csv"))
    return TestClient(api.app)


# ---------------------------------------------------------------- preparación de datos
def test_titulos():
    assert utils.obtener_titulo("Braund, Mr. Owen Harris") == "Mr"
    assert utils.obtener_titulo("Aubart, Mme. Leontine Pauline") == "Mrs"
    assert utils.obtener_titulo("Uruchurtu, Don. Manuel E") == "Raro"


def test_preparar_imagen():
    x = utils.preparar_imagen(Image.new("RGBA", (300, 200), (255, 0, 0, 255)))
    assert x.shape == (1, 64, 64, 3) and x.dtype == np.uint8


# ---------------------------------------------------------------- API
def test_api_fruta(cliente):
    buffer = io.BytesIO()
    Image.fromarray(np.load("muestras_prueba.npz")["imagenes"][0]).save(buffer, format="PNG")
    r = cliente.post("/frutas/predecir", files={"foto": ("kiwi.png", buffer.getvalue(), "image/png")})
    assert r.status_code == 200
    assert abs(sum(r.json()["probabilidades"].values()) - 1) < 0.02


def test_api_archivo_que_no_es_imagen(cliente):
    r = cliente.post("/frutas/predecir", files={"foto": ("texto.txt", b"hola", "text/plain")})
    assert r.status_code == 400


def test_api_titanic(cliente):
    mujer = {"clase": 1, "sexo": "mujer", "titulo": "Mrs", "edad": 38, "tarifa": 71.28, "puerto": "C"}
    hombre = {"clase": 3, "sexo": "hombre", "titulo": "Mr", "edad": 22, "tarifa": 7.25}
    p_mujer = cliente.post("/titanic/predecir", json=mujer).json()["probabilidad_sobrevivir"]
    p_hombre = cliente.post("/titanic/predecir", json=hombre).json()["probabilidad_sobrevivir"]
    assert p_mujer > 0.5 > p_hombre       # lo que mostraron los datos
    assert cliente.get("/monitoreo").json()["predicciones"] == 2


def test_api_datos_invalidos(cliente):
    r = cliente.post("/titanic/predecir", json={"clase": 4, "sexo": "hombre", "titulo": "Mr", "edad": -3})
    assert r.status_code == 422


# ---------------------------------------------------------------- control de calidad
def test_calidad_frutas():
    muestras = np.load("muestras_prueba.npz")
    X, Y = muestras["imagenes"], muestras["etiquetas"]
    pred = [int(np.argmax(api.modelo_frutas.predecir(X[i:i + 1]))) for i in range(len(X))]
    assert np.mean(np.array(pred) == Y) >= FRUTAS_EXACTITUD_MINIMA

    tiempos = []
    for _ in range(100):
        inicio = time.perf_counter()
        api.modelo_frutas.predecir(X[:1])
        tiempos.append((time.perf_counter() - inicio) * 1000)
    assert np.median(tiempos) < FRUTAS_LATENCIA_MAXIMA_MS
    assert os.path.getsize(api.MODELO_FRUTAS) / 1024 < FRUTAS_TAMANO_MAXIMO_KB


def test_calidad_titanic():
    df = pd.read_csv("datos/titanic.csv")
    X, Y = df.drop(columns=["Survived"]), df["Survived"]
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
    modelo = joblib.load(api.MODELO_TITANIC)
    entrenamiento, prueba = modelo.score(X_train, Y_train), modelo.score(X_test, Y_test)
    assert prueba >= TITANIC_EXACTITUD_MINIMA
    assert entrenamiento - prueba <= TITANIC_SOBREAJUSTE_MAXIMO
