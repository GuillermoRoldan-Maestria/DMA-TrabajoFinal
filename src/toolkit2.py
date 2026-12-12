"""
toolkit2.py — funciones reutilizables de las mini-prácticas de Data Mining Avanzado.

Cada función recibe los datos como argumento y devuelve un resultado:
no carga datasets por su cuenta ni depende de variables globales.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import is_regressor
from sklearn.datasets import fetch_openml
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate, learning_curve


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


def evaluate_model(model, X, y, k=5, random_state=42):
    """
    Aplica k-fold cross-validation y devuelve un DataFrame con la media
    y el desvío estándar de las métricas según el tipo de modelo.
    (Versión del Ejercicio 7; se agregó MAE en regresión.)

    Regresión     -> RMSE, MAE y R2   (k-fold común)
    Clasificación -> Accuracy, F1 y AUC (k-fold estratificado)
    """
    # El tipo se decide por el modelo (también funciona con un Pipeline o un
    # TransformedTargetRegressor), no por el tipo de y: un precio entero no es una clase.
    if is_regressor(model):
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
            "R2": "r2",
        }
    else:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {
            "Accuracy": "accuracy",
            "F1": "f1",
            "AUC": "roc_auc",
        }

    results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    filas = []
    for metrica in scoring.keys():
        scores = results[f"test_{metrica}"]
        if metrica in ("RMSE", "MAE"):
            scores = -scores  # scikit-learn devuelve los errores con signo negativo
        filas.append({
            "Métrica": metrica,
            "Media": np.mean(scores),
            "Desvío Std": np.std(scores),
        })

    return pd.DataFrame(filas).set_index("Métrica")


def explain_model(model, X_test, y_test, n_repeats=10, random_state=42,
                  top_n=15, color="#4C72B0", title=None):
    """
    Importancia por permutación sobre datos de prueba (Ejercicio 7).

    Mide cuánto empeora el modelo al mezclar al azar cada columna original:
    si el modelo es un Pipeline, el preprocesamiento se aplica adentro, así que la
    importancia queda por variable original (no por columna del one-hot).
    Regresión: aumento del RMSE. Clasificación: caída del AUC.

    Devuelve la figura (con las top_n variables) y el ranking completo.
    """
    if is_regressor(model):
        scoring, etiqueta = "neg_root_mean_squared_error", "Aumento del RMSE al permutar la variable"
    else:
        scoring, etiqueta = "roc_auc", "Caída del AUC al permutar la variable"

    perm = permutation_importance(
        model, X_test, y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    ranking = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    desvios = pd.Series(perm.importances_std, index=X_test.columns)

    # Se grafican solo las top_n más importantes (Ames tiene más de 70 variables)
    top = ranking.head(top_n)[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1.5))
    ax.barh(top.index, top.values, xerr=desvios[top.index], color=color, alpha=0.85, capsize=4)
    ax.set_xlabel(etiqueta)
    nombre = model.__class__.__name__
    ax.set_title(title or f"Importancia por permutación — {nombre}")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    return fig, ranking


def plot_learning_curves(model, X, y, k=5, n_cortes=8, random_state=42, title=None):
    """
    Curva de aprendizaje (Ejercicio 1): error de entrenamiento y de validación
    a medida que crece la cantidad de datos de entrenamiento.
    El gráfico se actualiza en vivo, corte por corte, con una barra de progreso.

    Regresión     -> error = RMSE (en las unidades de y)
    Clasificación -> error = 1 - Accuracy

    Devuelve la figura y una tabla con los valores de cada corte.
    """
    # Dibujo en vivo y barra de progreso: disponibles en Colab/Jupyter.
    # Fuera de un notebook la función igual corre y devuelve la figura.
    try:
        from IPython.display import display
    except ImportError:
        display = lambda *a, **kw: None
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda it, **kw: it

    if is_regressor(model):
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring, etiqueta = "neg_root_mean_squared_error", "Error (RMSE)"
        a_error = lambda s: -s.mean()            # scikit-learn devuelve el RMSE negativo
    else:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring, etiqueta = "accuracy", "Error de clasificación (1 - Accuracy)"
        a_error = lambda s: 1 - s.mean()

    # 1. Crear el gráfico vacío una sola vez
    fig, ax = plt.subplots(figsize=(8, 5))
    linea_train, = ax.plot([], [], "o-", label="Error de entrenamiento")
    linea_val, = ax.plot([], [], "s-", label="Error de validación")
    ax.set_title(title or "Curva de aprendizaje")
    ax.set_xlabel("Cantidad de datos de entrenamiento")
    ax.set_ylabel(etiqueta)
    ax.legend()
    ax.grid(True, alpha=0.3)
    visor = display(fig, display_id=True)

    # 2. Calcular corte por corte y actualizar el gráfico en vivo
    cortes = np.linspace(0.1, 1.0, n_cortes)
    filas = []
    for fraccion in tqdm(cortes, desc="Calculando curva de aprendizaje"):
        sizes, tr_scores, va_scores = learning_curve(
            model, X, y, cv=cv, train_sizes=[fraccion], scoring=scoring, n_jobs=-1
        )
        filas.append({"n_train": sizes[0],
                      "error_train": a_error(tr_scores),
                      "error_val": a_error(va_scores)})
        tabla = pd.DataFrame(filas)

        linea_train.set_data(tabla["n_train"], tabla["error_train"])
        linea_val.set_data(tabla["n_train"], tabla["error_val"])
        ax.relim(); ax.autoscale_view()          # escala automática: sirve para errores y para RMSE en dólares
        ax.set_ylim(bottom=0)
        if visor is not None:
            visor.update(fig)

    plt.close(fig)   # evita que Colab muestre el gráfico duplicado
    return fig, tabla
