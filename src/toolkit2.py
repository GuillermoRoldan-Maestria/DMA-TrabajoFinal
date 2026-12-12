"""
toolkit2.py — funciones reutilizables de las mini-prácticas de Data Mining Avanzado.

Cada función recibe los datos como argumento y devuelve un resultado:
no carga datasets por su cuenta ni depende de variables globales.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate


def cargar_dataset(nombre_archivo, openml_name, data_dir, version="active"):
    """
    Carga un dataset desde data_dir si ya fue descargado; si no, lo baja de OpenML
    y guarda una copia en CSV para las próximas corridas.
    """
    ruta = Path(data_dir) / nombre_archivo
    ruta.parent.mkdir(parents=True, exist_ok=True)

    if ruta.exists():
        df = pd.read_csv(ruta)
        origen = f"local ({ruta.name})"
    else:
        dataset = fetch_openml(name=openml_name, version=version, as_frame=True)
        df = dataset.frame
        df.to_csv(ruta, index=False)
        origen = f"OpenML ('{openml_name}') -> guardado en {ruta.name}"

    print(f"{openml_name:14s} | origen: {origen} | forma: {df.shape}")
    return df


def evaluate_model(model, X, y, k=5, metrics=("accuracy", "f1", "roc_auc"), semilla=42):
    """
    Evalúa un modelo con k-fold cross-validation (estratificado si es clasificación).

    Recibe:
        model   : un modelo o un Pipeline de scikit-learn (sin entrenar).
        X, y    : variables explicativas y variable objetivo.
        k       : cantidad de pliegues (por defecto 5).
        metrics : métricas a calcular, con los nombres que usa scikit-learn.
                  Para regresión, por ejemplo: ("neg_root_mean_squared_error", "r2").
        semilla : semilla de los pliegues, para que el resultado sea reproducible.
    Devuelve:
        Un DataFrame con una fila por métrica y dos columnas: media y desvío entre los k pliegues.
    """
    # Clasificador -> pliegues estratificados (conservan la proporción de cada clase);
    # regresor -> k-fold común. Se decide por el modelo y no por el tipo de y,
    # porque un precio entero (como SalePrice) no es una clase.
    if is_classifier(model):
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=semilla)
    else:
        cv = KFold(n_splits=k, shuffle=True, random_state=semilla)

    # Entrena y evalúa el modelo k veces; cada pliegue funciona una vez como prueba
    resultados = cross_validate(model, X, y, cv=cv, scoring=list(metrics))

    # Resume cada métrica con su media y su desvío entre pliegues
    tabla = pd.DataFrame(
        {m: [resultados[f"test_{m}"].mean(), resultados[f"test_{m}"].std()] for m in metrics},
        index=["media", "desvío"],
    ).T
    return tabla


# Pendientes de las mini-prácticas (pegar acá la versión del grupo):
#   plot_learning_curves  -> Ejercicio 1
#   explain_model         -> Ejercicio 7
