# Machine Learning: Evaluación 4

Integrantes:
- Luis Aros
- Romina Caucao
- Marcelo Iglesias

Profesor Asignatura:
- Emilio Gonzalo Soto Rojas

Versión final de los dos proyectos de la asignatura: **supervivencia en el Titanic** y **clasificación de frutas**
con una red convolucional. En esta etapa se mejoraron los modelos de la evaluación 3, se optimizaron y se dejaron
funcionando en una API local.

## Archivos

| Archivo 						| Qué contiene |
|---							|---|
| `01_titanic.ipynb` 			| Titanic v2: variables nuevas, validación cruzada, comparación de modelos y poda del árbol |
| `02_frutas_cnn.ipynb` 		| Red de frutas v2: entrenamiento con fondos de color y nueva arquitectura |
| `03_optimizacion.ipynb` 		| Requerimientos, medición de latencia y tamaño, conversión a TensorFlow Lite, cuantificación y prueba de la API |
| `utils.py` 					| Funciones que comparten los notebooks y la API (preparación de datos) |
| `app.py` 						| API local con los dos modelos |
| `test_modelos.py` 			| Pruebas automáticas y control de calidad de los modelos |
| `.github/workflows/ci.yml` 	| Integración continua en GitHub |
| `modelos/` 					| Modelos entrenados y `metricas.json` (versión y resultados de cada modelo) |

## Resultados

| Titanic 								| v1 (eval. 3) 					| v2 						|
|---									|							 ---|						 ---|
| Modelo 								| Árbol sin límite (151 hojas) 	| Árbol podado (6 hojas) 	|
| Exactitud entrenamiento / prueba 		| 98,2 % / 82,1 % 				| 83,1 % / 83,2 % 			|
| Validación cruzada 					| 77,1 % 						| 83,3 % 					|

| Frutas 									| v1 (eval. 3) 	| v2 optimizada (TF Lite) 	|
|										 ---|			 ---|						 ---|
| Tamaño del modelo 						| 13,1 MB 		| 105 KB 					|
| Tiempo por foto (1 núcleo de CPU) 		| 10,3 ms 		| 0,17 ms 					|
| Exactitud con fondo blanco 				| 100 % 		| 100 % 					|
| Exactitud con los fondos de la eval. 3 	| 61,7 % 		| 97,5 % 					|
| Exactitud con fondos nunca vistos 		| 45,4 % 		| 79,2 % 					|

## Cómo ejecutarlo

Se necesita Python 3.12 (sirve de 3.10 a 3.13) y Git.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
```

Después ejecutar los notebooks **en orden** (01, 02, 03). El 02 descarga las fotos de frutas y entrena la red
(entre 10 y 15 minutos en CPU). Si se vuelve a entrenar, los resultados pueden variar unos ±2 puntos.

En Google Colab: subir la carpeta comprimida, descomprimirla con `!unzip -q proyecto_ml.zip`, entrar con
`%cd proyecto_ml`, instalar `!pip install -q ai-edge-litert scikit-learn==1.9.1` y abrir los notebooks.

## Despliegue local

```
uvicorn app:app --port 8000
```

Abrir **http://localhost:8000/docs**. Desde esa página se puede probar cada ruta: subir una foto en
`/frutas/predecir` o enviar los datos de un pasajero en `/titanic/predecir`. La ruta `/monitoreo` muestra un resumen
de las predicciones hechas.

La API usa el intérprete liviano de TF Lite (`ai-edge-litert`, 53 MB) en vez de TensorFlow completo (1.287 MB).
Para usar otro modelo (por ejemplo, volver a uno anterior si el nuevo falla) se cambia una variable de entorno:
`MODELO_FRUTAS=modelos/otro_modelo.tflite`.

## Plan de acción para producción

**Escenario.** El clasificador de frutas se usaría en la caja de autoservicio de una verdulería: la cámara toma la foto y
el sistema reconoce la fruta. Corre en un computador básico **sin tarjeta gráfica** y sin depender de internet.

**Requerimientos** (medidos en el notebook 03)

| Requerimiento 					| Meta 		| Resultado |
|								 ---|		 ---|		 ---|
| Tiempo por foto 					| < 20 ms 	| 0,17 ms 	|
| Tamaño del modelo 				| < 1 MB 	| 105 KB 	|
| Exactitud perdida al optimizar 	| ≤ 1 punto | 0 puntos 	|
| Tiempo por pasajero (Titanic) 	| < 10 ms 	| 4,9 ms 	|

**Fases**

| Fase | Qué se hace | Estado |
|---|---|---|
| 1. Mejorar modelos 	| Versiones v2 de ambos modelos (notebooks 01 y 02) 			| Hecho |
| 2. Optimizar 			| Medir y convertir a TF Lite con cuantificación (notebook 03) 	| Hecho |
| 3. API 				| `app.py` con los dos modelos, probada en local 				| Hecho |
| 4. Automatizar 		| Pruebas y control de calidad en GitHub Actions 				| Hecho |
| 5. Piloto 			| Probar en un computador de caja con fotos reales (mínimo 30 por fruta, etiquetadas con el etiquetador de la eval. 3). Meta: 85 % de exactitud 						| Pendiente |
| 6. Producción 		| Instalar en las cajas y revisar `/monitoreo` cada semana 		| Pendiente |

Si el piloto no llega al 85 %, las fotos reales se agregan al entrenamiento y se vuelve a la fase 1.

**Riesgos.** Que las fotos reales sean distintas a las de entrenamiento (por eso el piloto y el monitoreo) y que llegue
una fruta que el modelo no conoce. Para lo segundo, la API responde `"seguro": false` cuando la confianza es menor a 60 %.

## Integración continua (CI/CD) y MLOps

En Machine Learning no solo cambia el código, también cambian los datos y los modelos. Por eso el flujo prueba los tres:

1. Se sube un cambio a GitHub (código, datos o un modelo reentrenado).
2. GitHub Actions (`ci.yml`) instala las dependencias y corre `test_modelos.py`.
3. Las pruebas revisan que la preparación de datos y la API funcionen, y además hacen de **control de calidad**:
   el modelo de frutas tiene que acertar al menos 70 % en 60 fotos con fondos nunca vistos, responder en menos de
   20 ms y pesar menos de 1 MB; el del Titanic tiene que tener al menos 80 % en prueba y no estar sobreajustado.
4. Si algo falla, el cambio queda marcado en rojo y no se despliega. Si pasa, se puede desplegar.

**Versionado.** El código se versiona con Git. Los modelos llevan la versión en el nombre (`v1`, `v2`) y
`modelos/metricas.json` anota la fecha, los parámetros y los resultados de cada uno.

**Reentrenamiento.** Cuando el monitoreo muestre que la confianza baja o que más del 10 % de las respuestas son
"no seguro", se agregan fotos nuevas, se ejecutan los notebooks 02 y 03 y se sube el modelo nuevo. Las pruebas lo
revisan antes de que reemplace al anterior.

## Pruebas

```
pytest -v
```
