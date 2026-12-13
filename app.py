"""
API local para usar los dos modelos.

Iniciar:   uvicorn app:app --port 8000
Probar:    abrir http://localhost:8000/docs  (se puede subir una foto o enviar un pasajero desde ahí)

Rutas:
    GET  /salud             estado de la API y archivos de cada modelo
    POST /frutas/predecir   recibe una foto y responde qué fruta es
    POST /titanic/predecir  recibe los datos de un pasajero y responde si sobreviviría
    GET  /monitoreo         resumen de las predicciones hechas (cantidad, latencia, confianza)
"""
import csv
import io
import os
import threading
import time
from datetime import datetime
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

import utils

try:
    # Intérprete liviano de TF Lite: así la API no necesita TensorFlow completo (más de 1 GB menos)
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    from tensorflow.lite import Interpreter

REGISTRO = os.path.join("registros", "predicciones.csv")
# Bajo este valor la API avisa que no está segura, en vez de dar una respuesta equivocada con confianza
UMBRAL_CONFIANZA = 0.60

# Archivos de los modelos. El de frutas es el que eligió el notebook 03 (anotado en metricas.json).
# Se pueden cambiar con variables de entorno, por ejemplo para volver a una versión anterior
# si la nueva falla:  MODELO_FRUTAS=modelos/otro_modelo.tflite
_elegido = utils.leer_metricas().get("produccion", {}).get("frutas", {}).get("archivo")
MODELO_FRUTAS = os.getenv("MODELO_FRUTAS", _elegido or "modelos/cnn_frutas_v2_dinamico.tflite")
MODELO_TITANIC = os.getenv("MODELO_TITANIC", "modelos/titanic_v2.joblib")


class ClasificadorFrutas:
    """Carga el modelo TF Lite una sola vez y lo deja listo para responder."""

    def __init__(self, ruta):
        self.interprete = Interpreter(model_path=ruta, num_threads=1)
        self.interprete.allocate_tensors()
        self.entrada = self.interprete.get_input_details()[0]
        self.salida = self.interprete.get_output_details()[0]
        # El intérprete no se puede usar desde dos peticiones al mismo tiempo, así que
        # cada predicción espera su turno (con un modelo de 0,2 ms la espera es mínima).
        self.candado = threading.Lock()

    def predecir(self, x):
        """x: foto ya preparada, forma (1, 64, 64, 3) uint8. Devuelve 6 probabilidades."""
        with self.candado:
            self.interprete.set_tensor(self.entrada["index"], x.astype(self.entrada["dtype"]))
            self.interprete.invoke()
            y = self.interprete.get_tensor(self.salida["index"])[0]
        if self.salida["dtype"] == np.uint8:          # modelos int8: pasar de 0-255 a probabilidades
            escala, cero = self.salida["quantization"]
            y = (y.astype("float32") - cero) * escala
        return y


# Los modelos se cargan al iniciar la API y no en cada petición: cargar un modelo toma
# mucho más tiempo que usarlo, y así cada respuesta sale en milisegundos.
modelo_frutas = ClasificadorFrutas(MODELO_FRUTAS)
modelo_titanic = joblib.load(MODELO_TITANIC)

app = FastAPI(title="API Machine Learning: frutas y Titanic", version="2.0")
_candado_registro = threading.Lock()


def registrar(modelo, resultado, confianza, latencia_ms):
    """Anota cada predicción en un CSV para poder revisar después cómo se comporta el modelo."""
    os.makedirs(os.path.dirname(REGISTRO), exist_ok=True)
    with _candado_registro:
        nuevo = not os.path.exists(REGISTRO)
        with open(REGISTRO, "a", newline="", encoding="utf-8") as f:
            escritor = csv.writer(f)
            if nuevo:
                escritor.writerow(["fecha", "modelo", "resultado", "confianza", "latencia_ms"])
            escritor.writerow([datetime.now().isoformat(timespec="seconds"), modelo, resultado,
                               round(float(confianza), 4), round(latencia_ms, 3)])


@app.get("/", include_in_schema=False)
def inicio():
    return RedirectResponse("/docs")


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_frutas": MODELO_FRUTAS, "modelo_titanic": MODELO_TITANIC,
            "clases": utils.CLASES}


@app.post("/frutas/predecir")
async def predecir_fruta(foto: UploadFile = File(...)):
    contenido = await foto.read()
    try:
        imagen = Image.open(io.BytesIO(contenido))
        imagen.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "El archivo no es una imagen válida.")

    inicio = time.perf_counter()
    probabilidades = modelo_frutas.predecir(utils.preparar_imagen(imagen))
    latencia_ms = (time.perf_counter() - inicio) * 1000

    i = int(np.argmax(probabilidades))
    confianza = float(probabilidades[i])
    registrar("frutas", utils.CLASES[i], confianza, latencia_ms)
    return {
        "fruta": utils.CLASES[i],
        "confianza": round(confianza, 4),
        "seguro": confianza >= UMBRAL_CONFIANZA,
        "probabilidades": {c: round(float(p), 4) for c, p in zip(utils.CLASES, probabilidades)},
        "latencia_ms": round(latencia_ms, 3),
    }


class Pasajero(BaseModel):
    """Datos de un pasajero. Los rangos evitan valores imposibles (edad negativa, clase 4, etc.)."""
    clase: Literal[1, 2, 3]
    sexo: Literal["hombre", "mujer"]
    titulo: Literal["Mr", "Mrs", "Miss", "Master", "Otro"] = Field(
        description="Mr: hombre adulto, Mrs: mujer casada, Miss: mujer soltera, Master: niño")
    edad: Optional[float] = Field(None, ge=0, le=100, description="Vacío si no se conoce")
    hermanos_conyuges: int = Field(0, ge=0, le=10)
    padres_hijos: int = Field(0, ge=0, le=10)
    tarifa: Optional[float] = Field(None, ge=0, le=600)
    cabina: Optional[str] = Field(None, max_length=15, description="Ej: C85")
    puerto: Literal["C", "Q", "S"] = "S"


@app.post("/titanic/predecir")
def predecir_titanic(p: Pasajero):
    # Se arma una fila con las mismas columnas del titanic.csv, que es lo que espera el modelo
    fila = pd.DataFrame([{
        "PassengerId": 0, "Pclass": p.clase, "Name": f"Pasajero, {p.titulo}. Nuevo",
        "Sex": "male" if p.sexo == "hombre" else "female",
        "Age": np.nan if p.edad is None else p.edad,
        "SibSp": p.hermanos_conyuges, "Parch": p.padres_hijos, "Ticket": "",
        "Fare": np.nan if p.tarifa is None else p.tarifa,
        "Cabin": p.cabina or np.nan, "Embarked": p.puerto,
    }])
    inicio = time.perf_counter()
    probabilidad = float(modelo_titanic.predict_proba(fila)[0, 1])
    latencia_ms = (time.perf_counter() - inicio) * 1000
    sobrevive = probabilidad >= 0.5
    registrar("titanic", "sobrevive" if sobrevive else "no_sobrevive",
              probabilidad if sobrevive else 1 - probabilidad, latencia_ms)
    return {"sobrevive": sobrevive, "probabilidad_sobrevivir": round(probabilidad, 4),
            "latencia_ms": round(latencia_ms, 3)}


@app.get("/monitoreo")
def monitoreo():
    """
    Si la confianza promedio baja o aumentan las respuestas "no seguro", es señal de que
    llegan fotos distintas a las de entrenamiento y habría que reentrenar.
    """
    if not os.path.exists(REGISTRO):
        return {"predicciones": 0}
    datos = pd.read_csv(REGISTRO)
    resumen = {"predicciones": len(datos)}
    for nombre, grupo in datos.groupby("modelo"):
        resumen[nombre] = {
            "cantidad": len(grupo),
            "latencia_mediana_ms": round(float(grupo["latencia_ms"].median()), 3),
            "confianza_promedio": round(float(grupo["confianza"].mean()), 4),
            "porcentaje_no_seguro": round(float((grupo["confianza"] < UMBRAL_CONFIANZA).mean() * 100), 1),
        }
    return resumen
