"""
Funciones que usan los notebooks, la API y las pruebas.

Están en un solo archivo para que todos usen exactamente el mismo código:
si el notebook preparara los datos de una forma y la API de otra, el modelo
recibiría datos distintos a los que conoce y se equivocaría sin avisar.
"""
import glob
import json
import os
import re
import shutil
import subprocess
from datetime import datetime

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


# ======================================================================
# TITANIC
# ======================================================================
# Columnas que se usan al final, ya creadas las variables nuevas
CATEGORICAS = ["Sex", "Embarked", "Titulo", "Cubierta"]
NUMERICAS = ["Pclass", "Age", "SibSp", "Parch", "Fare",
             "TamanoFamilia", "ViajaSolo", "EdadDesconocida"]

# Mediana de la tarifa en el dataset. En el CSV no falta ninguna, pero en la API
# alguien podría no enviarla.
TARIFA_MEDIANA = 14.45

# Títulos poco frecuentes se agrupan en "Raro" para que cada grupo tenga
# suficientes pasajeros (Dr, Rev, Col, Major, Countess, etc. suman solo 23).
_EQUIVALENTES = {"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"}
_COMUNES = {"Mr", "Mrs", "Miss", "Master"}


def obtener_titulo(nombre):
    """'Braund, Mr. Owen Harris' -> 'Mr'. Si no se encuentra, 'Raro'."""
    encontrado = re.search(r",\s*([^\.]+)\.", str(nombre))
    if not encontrado:
        return "Raro"
    titulo = _EQUIVALENTES.get(encontrado.group(1).strip(), encontrado.group(1).strip())
    return titulo if titulo in _COMUNES else "Raro"


def crear_variables(df):
    """
    Agrega las variables nuevas a partir de las columnas originales del CSV.
    Solo hace cálculos fila por fila, así que sirve igual para 1 pasajero o para 891.
    """
    d = df.copy()
    d["Titulo"] = d["Name"].map(obtener_titulo)
    d["TamanoFamilia"] = d["SibSp"] + d["Parch"] + 1          # el pasajero + sus familiares
    d["ViajaSolo"] = (d["TamanoFamilia"] == 1).astype(int)
    # En la validación se vio que los pasajeros sin edad sobrevivieron menos (29,4 % vs 40,6 %),
    # así que ese dato se guarda antes de rellenar la edad.
    d["EdadDesconocida"] = d["Age"].isna().astype(int)
    # La cubierta es la letra de la cabina (A, B, C...). "U" = desconocida.
    # La cubierta "T" tiene un solo pasajero, se junta con las desconocidas.
    # (astype(object) evita un aviso de pandas cuando la columna llega vacía desde la API)
    d["Cubierta"] = d["Cabin"].astype(object).fillna("U").astype(str).str[0].replace({"T": "U"})
    d["Embarked"] = d["Embarked"].astype(object).fillna("S")   # puerto más frecuente
    d["Fare"] = d["Fare"].fillna(TARIFA_MEDIANA)
    return d


class ImputadorEdadPorTitulo(BaseEstimator, TransformerMixin):
    """
    Rellena la edad que falta con la mediana de los pasajeros con el mismo título.
    En la versión 1 se usaba la mediana de todos (28 años), lo que le ponía 28 años
    también a niños ("Master", cuya mediana es de unos 3 años). Las medianas se calculan solo con
    los datos de entrenamiento (en fit), para no usar información del conjunto de prueba.
    """

    def fit(self, X, y=None):
        self.medianas_ = X.groupby("Titulo")["Age"].median().to_dict()
        self.mediana_general_ = float(X["Age"].median())
        return self

    def transform(self, X):
        X = X.copy()
        reemplazo = X["Titulo"].map(self.medianas_).fillna(self.mediana_general_)
        X["Age"] = X["Age"].fillna(reemplazo)
        return X


def construir_pipeline(modelo, escalar=False):
    """
    Une todos los pasos en un solo objeto:
    crear variables -> rellenar edad -> pasar texto a números -> modelo.
    Así el modelo guardado recibe las columnas originales del CSV y hace todo solo.
    escalar=True deja las variables numéricas en la misma escala (media 0),
    lo necesita la regresión logística; a los árboles les da lo mismo.
    """
    columnas = ColumnTransformer([
        ("texto", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("numeros", StandardScaler() if escalar else "passthrough", NUMERICAS),
    ])
    return Pipeline([
        ("variables", FunctionTransformer(crear_variables)),
        ("edad", ImputadorEdadPorTitulo()),
        ("columnas", columnas),
        ("modelo", modelo),
    ])


# ======================================================================
# FRUTAS
# ======================================================================
# Nombre de la carpeta en Fruits-360 -> nombre de la clase
CLASES_ORIGEN = {
    "Apple Red 1": "manzana",
    "Banana 1": "platano",
    "Kiwi 1": "kiwi",
    "Lemon 1": "limon",
    "Orange 1": "naranja",
    "Pear 1": "pera",
}
# Orden alfabético = orden de las salidas de la red (0 = kiwi ... 5 = platano)
CLASES = sorted(CLASES_ORIGEN.values())
TAM = (64, 64)              # resolución con la que trabaja la red
CARPETA = os.path.join("datos", "frutas")
REPO = "https://github.com/fruits-360/fruits-360-100x100"


# ---------------------------------------------------------------- descarga
def descargar_frutas(destino=CARPETA):
    """Descarga solo las 6 carpetas necesarias (unos 30 MB) y las copia con nombres en español."""
    if os.path.exists(os.path.join(destino, "entrenamiento")):
        return
    tmp = "fruits360_tmp"
    if not os.path.exists(tmp):
        # --filter y --sparse: clona el repositorio sin bajar las imágenes de las 200 frutas
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, tmp], check=True)
    carpetas = [f"{parte}/{c}/" for parte in ("Training", "Test") for c in CLASES_ORIGEN]
    subprocess.run(["git", "-C", tmp, "sparse-checkout", "set", "--no-cone", *carpetas], check=True)
    for parte, nombre in (("Training", "entrenamiento"), ("Test", "prueba")):
        for origen, clase in CLASES_ORIGEN.items():
            shutil.copytree(f"{tmp}/{parte}/{origen}", f"{destino}/{nombre}/{clase}", dirs_exist_ok=True)
    shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------- fondos
def fondo_aleatorio(rng, tam=100):
    """Fondo liso, degradado o con ruido (el mismo generador de la evaluación 3)."""
    tipo = rng.integers(3)
    color = rng.integers(40, 220, size=3)
    if tipo == 0:
        fondo = np.ones((tam, tam, 3)) * color
    elif tipo == 1:
        otro = rng.integers(40, 220, size=3)
        t = np.linspace(0, 1, tam)[:, None, None]
        fondo = np.broadcast_to((1 - t) * color + t * otro, (tam, tam, 3))
    else:
        fondo = color + rng.normal(0, 25, size=(tam, tam, 3))
    return np.clip(fondo, 0, 255)


def fondo_nuevo(rng, tam=100):
    """
    Fondos de tipos que la red NUNCA ve al entrenar: cuadros (mantel), rayas (madera)
    y manchas. Sirven para medir la generalización de forma más honesta, porque
    si se probara solo con los mismos tipos de fondo del entrenamiento el resultado
    sería demasiado optimista.
    """
    c1 = tuple(int(v) for v in rng.integers(30, 230, 3))
    c2 = tuple(int(v) for v in rng.integers(30, 230, 3))
    img = Image.new("RGB", (tam, tam), c1)
    lapiz = ImageDraw.Draw(img)
    tipo = rng.integers(3)
    if tipo == 0:                                       # cuadros
        lado = int(rng.integers(8, 20))
        for y in range(0, tam, lado):
            for x in range(0, tam, lado):
                if (x // lado + y // lado) % 2:
                    lapiz.rectangle([x, y, x + lado - 1, y + lado - 1], fill=c2)
    elif tipo == 1:                                     # rayas en un ángulo al azar
        ancho = int(rng.integers(4, 12))
        for y in range(0, tam, 2 * ancho):
            lapiz.rectangle([0, y, tam, y + ancho - 1], fill=c2)
        img = img.rotate(float(rng.uniform(0, 180)), fillcolor=c1)
    else:                                               # manchas de colores
        for _ in range(12):
            x, y = rng.integers(0, tam, 2)
            r = int(rng.integers(5, 20))
            color = tuple(int(v) for v in rng.integers(30, 230, 3))
            lapiz.ellipse([x - r, y - r, x + r, y + r], fill=color)
    return np.asarray(img).astype(float)


def poner_sobre_fondo(ruta, rng, generador=fondo_aleatorio, escala=(0.6, 0.9), brillo=(0.6, 1.3), desenfoque=0.0):
    """
    Saca la fruta de su fondo blanco y la pega, más pequeña y en otra posición,
    sobre un fondo nuevo. Después cambia el brillo (otra iluminación).
    """
    img = np.asarray(Image.open(ruta).convert("RGB")).astype(float)
    mascara = img.min(axis=2) < 235                      # True donde hay fruta (no es blanco)
    lado = int(100 * rng.uniform(*escala))
    fruta = np.asarray(Image.fromarray(img.astype("uint8")).resize((lado, lado)))
    masc = np.asarray(Image.fromarray((mascara * 255).astype("uint8")).resize((lado, lado))) > 127
    lienzo = generador(rng).copy()
    x0, y0 = rng.integers(0, 100 - lado + 1, size=2)
    zona = lienzo[y0:y0 + lado, x0:x0 + lado]
    zona[masc] = fruta[masc]
    salida = Image.fromarray(lienzo.astype("uint8"))
    if desenfoque:
        salida = salida.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, desenfoque))))
    return ImageEnhance.Brightness(salida).enhance(rng.uniform(*brillo))


# ---------------------------------------------------------------- conjuntos
def _rutas(parte, clase, base=CARPETA):
    return sorted(glob.glob(os.path.join(base, parte, clase, "*")))


def generar_prueba_simulada(base=CARPETA, por_clase=40, semilla=42):
    """
    El mismo conjunto de la evaluación 3 (misma semilla y mismo orden), para poder
    comparar la versión 2 con el 61,7 % de la versión 1. Devuelve las fotos usadas.
    """
    destino = os.path.join(base, "condiciones_reales_simuladas")
    rng = np.random.default_rng(semilla)
    usadas = set()
    for c in CLASES:
        os.makedirs(os.path.join(destino, c), exist_ok=True)
        for i, r in enumerate(rng.choice(_rutas("prueba", c, base), por_clase, replace=False)):
            usadas.add(str(r))
            salida = os.path.join(destino, c, f"sim_{i:03d}.jpg")
            if not os.path.exists(salida):
                poner_sobre_fondo(r, rng).save(salida)
            else:
                poner_sobre_fondo(r, rng)          # mantiene igual la secuencia del azar
    return usadas


def generar_fondos_entrenamiento(base=CARPETA, semilla=7):
    """Una copia de cada foto de entrenamiento sobre un fondo de color (duplica los datos)."""
    destino = os.path.join(base, "entrenamiento_fondos")
    if os.path.exists(destino):
        return
    rng = np.random.default_rng(semilla)
    for c in CLASES:
        os.makedirs(os.path.join(destino, c), exist_ok=True)
        for r in _rutas("entrenamiento", c, base):
            poner_sobre_fondo(r, rng).save(os.path.join(destino, c, "f_" + os.path.basename(r)))


def generar_validacion(excluir, base=CARPETA, por_clase=30, semilla=8):
    """
    Validación con fotos de la carpeta de prueba (otra sesión de fotos, no fotogramas vecinos
    de las de entrenamiento) puestas sobre fondos de color. Así la validación sí se parece a
    lo que se busca lograr. No usa las fotos de la prueba simulada (excluir).
    """
    destino = os.path.join(base, "validacion")
    rng = np.random.default_rng(semilla)
    usadas = set()
    for c in CLASES:
        disponibles = [r for r in _rutas("prueba", c, base) if r not in excluir]
        os.makedirs(os.path.join(destino, c), exist_ok=True)
        for i, r in enumerate(rng.choice(disponibles, por_clase, replace=False)):
            usadas.add(str(r))
            salida = os.path.join(destino, c, f"val_{i:03d}.jpg")
            if not os.path.exists(salida):
                poner_sobre_fondo(r, rng).save(salida)
    return usadas


def generar_prueba_fondos_nuevos(excluir, base=CARPETA, por_clase=40, semilla=123):
    """Prueba más exigente: fondos de tipos nunca vistos, fruta más chica y algo desenfocada."""
    destino = os.path.join(base, "prueba_fondos_nuevos")
    if os.path.exists(destino):
        return
    rng = np.random.default_rng(semilla)
    for c in CLASES:
        disponibles = [r for r in _rutas("prueba", c, base) if r not in excluir]
        os.makedirs(os.path.join(destino, c), exist_ok=True)
        for i, r in enumerate(rng.choice(disponibles, por_clase, replace=False)):
            img = poner_sobre_fondo(r, rng, generador=fondo_nuevo, escala=(0.45, 0.8),
                                    brillo=(0.5, 1.4), desenfoque=0.8)
            img.save(os.path.join(destino, c, f"nuevo_{i:03d}.jpg"))


# ---------------------------------------------------------------- foto -> modelo
def preparar_imagen(imagen):
    """
    Deja una foto lista para el modelo: RGB, 64x64, valores 0-255 en uint8,
    con forma (1, 64, 64, 3). La normalización a 0-1 la hace la propia red
    (capa Rescaling), así nadie se puede olvidar de hacerla.
    Acepta una ruta o una imagen de Pillow ya abierta.
    """
    if not isinstance(imagen, Image.Image):
        imagen = Image.open(imagen)
    imagen = imagen.convert("RGB").resize(TAM, Image.BILINEAR)
    return np.asarray(imagen, dtype=np.uint8)[None, ...]


# ======================================================================
# REGISTRO DE MODELOS (modelos/metricas.json)
# ======================================================================
# Versión simple de un "registro de modelos": cada vez que se entrena queda anotado
# qué versión es, cuándo se entrenó y cuánto obtuvo. La API y las pruebas lo leen.
RUTA_METRICAS = os.path.join("modelos", "metricas.json")


def leer_metricas(ruta=RUTA_METRICAS):
    if not os.path.exists(ruta):
        return {}
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def guardar_metricas(seccion, datos, ruta=RUTA_METRICAS):
    """Actualiza solo la sección indicada ("titanic", "frutas", ...) sin borrar las demás."""
    todo = leer_metricas(ruta)
    datos = dict(datos)
    datos["fecha"] = datetime.now().isoformat(timespec="seconds")
    todo[seccion] = datos
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(todo, f, indent=2, ensure_ascii=False)
    return todo
