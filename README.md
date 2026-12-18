# Trabajo Final - Data Mining Avanzado

Repositorio del Trabajo Final de la materia Data Mining Avanzado (Maestría en Ciencia de Datos, Universidad Austral, cohorte virtual 2026-2027).

**Docente:** Martín Volpacchio  
**Profesor ayudante:** Ramón López  

**Integrantes:**
- Mariela Bautista
- Denise Mitacek
- Silvina Muzio
- Julián Postacchini
- Guillermo Roldán

## Propósito del proyecto

Este repositorio reúne las mini-prácticas de la materia (Ejercicios 1 a 9) y el proyecto integrador del Ejercicio 10: un pipeline modular y reproducible de Machine Learning para datos tabulares, probado sobre dos problemas distintos:

- **Adult Income** (clasificación binaria: estimar si el ingreso anual supera los 50.000 USD).
- **Ames House Prices** (regresión: estimar el precio de venta de viviendas en USD).

El pipeline encapsula el preprocesamiento dentro de `ColumnTransformer` y `Pipeline` de scikit-learn para evitar data leakage, compara cuatro familias de modelos (SVM, Random Forest, Gradient Boosting y MLP), busca hiperparámetros con `RandomizedSearchCV`, selecciona automáticamente el mejor modelo según validación cruzada de 5 folds, registra corridas y artefactos en MLflow y genera los gráficos de interpretación (importancia por permutación y curvas de aprendizaje).

## Estructura del repositorio

- `data/raw/`: datasets originales sin modificar (`adult.csv` y `ames.csv`).
- `src/toolkit.py`: funciones reutilizables extraídas de las mini-prácticas (`cargar_dataset`, `evaluate_model`, `explain_model` y `plot_learning_curves`).
- `notebooks/Ejercicio10_TrabajoIntegrador.ipynb`: cuaderno principal con el desarrollo completo de las etapas I a VII.
- `notebooks/miniPracticas/`: notebooks individuales de los ejercicios 1 a 9.
- `reports/`: tablas de resultados (`.csv`) y gráficos exportados (`.png`).
- `requirements.txt`: librerías necesarias para reproducir el entorno.

## Cómo ejecutar el proyecto

### En local

Clonar el repositorio e instalar las dependencias:

    git clone https://github.com/GuillermoRoldan-Maestria/DMA-TrabajoFinal.git
    cd DMA-TrabajoFinal
    pip install -r requirements.txt

Abrir `notebooks/Ejercicio10_TrabajoIntegrador.ipynb` y ejecutar las celdas en orden. El notebook detecta automáticamente que corre en local y arma las rutas respecto de la raíz del proyecto.

Para consultar el registro de experimentos en MLflow una vez finalizada la corrida:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

### En Google Colab

Abrir `notebooks/Ejercicio10_TrabajoIntegrador.ipynb` con el botón "Open in Colab" del encabezado. La primera celda clona el repositorio, instala `mlflow` si no está presente y configura las rutas de trabajo.

Todas las particiones, búsquedas y modelos utilizan la semilla fija `RANDOM_STATE = 196817`.

## Cómo ejecutar el pipeline sobre un dataset nuevo

Para reutilizar el flujo del Ejercicio 10 con otro dataset tabular (clasificación binaria o regresión):

1. **Cargar los datos:** guardar el archivo CSV en `data/raw/` o pasar el nombre del dataset en OpenML a `cargar_dataset` para descargarlo automáticamente.
2. **Definir variables y objetivo:** separar `X` e `y`, descartar identificadores o columnas posteriores al evento (para evitar filtración temporal) y resolver los faltantes con significado de dominio antes de dividir la base.
3. **Reservar el conjunto de prueba:** dividir `X` e `y` en entrenamiento y prueba (por ejemplo, 80/20 con `train_test_split`, usando `stratify=y` en clasificación) antes de calcular cualquier estadístico.
4. **Encapsular el preprocesamiento en un `Pipeline`:** separar columnas numéricas y categóricas en un `ColumnTransformer` (imputación por mediana y `StandardScaler` para numéricas; moda y `OneHotEncoder(handle_unknown="ignore", min_frequency=...)` para categóricas) y encadenarlo con cada modelo. En regresión con objetivo asimétrico, envolver el pipeline en un `TransformedTargetRegressor` (logaritmo y estandarización).
5. **Evaluar baseline y optimizar hiperparámetros:** medir cada modelo por defecto con `evaluate_model(modelo, X_train, y_train, k=5)` y correr `RandomizedSearchCV` usando `scoring="roc_auc"` en clasificación o `"neg_root_mean_squared_error"` en regresión.
6. **Seleccionar ganador e interpretar:** ordenar la tabla de validación por la métrica media en CV (sin mirar `test`), evaluar el modelo elegido una sola vez sobre `X_test` y ejecutar `explain_model(mejor_modelo, X_test, y_test)` y `plot_learning_curves(mejor_modelo, X_train, y_train)`. Las funciones de `src/toolkit.py` detectan automáticamente si el estimador es clasificador o regresor.

Ejemplo mínimo de carga e importación desde `src/toolkit.py`:

    from pathlib import Path
    from toolkit import cargar_dataset, evaluate_model, explain_model, plot_learning_curves

    df = cargar_dataset("mi_dataset.csv", "nombre_en_openml", Path("data/raw"))
