"""
toolkit2.py — funciones reutilizables de las mini-prácticas de Data Mining Avanzado.

Cada función recibe los datos como argumento y devuelve un resultado:
no carga datasets por su cuenta ni depende de variables globales.

Contenido
---------
Carga de datos
    cargar_dataset         Lee un CSV local o lo descarga de OpenML.
Evaluación e interpretación de modelos (usadas en el Ejercicio 10)
    evaluate_model         Validación cruzada: media y desvío de las métricas (Ej. 4 y 7).
    explain_model          Importancia por permutación (Ej. 7).
    plot_learning_curves   Curva de aprendizaje en vivo (Ej. 1).
Exploración
    explore_2d             Proyección a 2 dimensiones con PCA, Kernel PCA y t-SNE (Ej. 5).
SVM
    dibujar_fronteras      Frontera de decisión de un clasificador sobre 2 variables (Ej. 3).
    svm_kernels            Compara kernels, C y gamma sobre 2 variables y elige el mejor (Ej. 3).
Clustering
    profile_clusters       Perfil de los grupos de un clustering y silueta global (Ej. 6).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import is_regressor
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA, KernelPCA
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import (StratifiedKFold, KFold, cross_validate,
                                     cross_val_score, learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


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


# ==============================================================================
# Exploración (Ejercicio 5)
# ==============================================================================
def explore_2d(X, y=None, perplexity=30.0, gamma=0.015, max_filas=3000,
               random_state=42, title=None):
    """
    Proyecta los datos a 2 dimensiones con tres métodos y los grafica lado a lado:
    PCA (lineal), Kernel PCA con kernel RBF (no lineal) y t-SNE (no lineal, preserva vecinos).
    (Versión del Ejercicio 5, adaptada para recibir los datos en lugar de usar siempre los dígitos.)

    Recibe:
        X          : matriz numérica ya preprocesada (por ejemplo, la salida de un ColumnTransformer).
        y          : etiqueta o valor de cada fila, para colorear los puntos (opcional).
        perplexity : parámetro de t-SNE (cantidad aproximada de vecinos que mira cada punto).
        gamma      : parámetro del kernel RBF de Kernel PCA.
        max_filas  : t-SNE y Kernel PCA son lentos con muchos datos; si X tiene más filas,
                     se usa una muestra al azar de este tamaño.
    Devuelve:
        La figura y un diccionario con las coordenadas 2D de cada método y la varianza
        explicada por las dos componentes de PCA.
    """
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    y = None if y is None else np.asarray(y)
    if len(X) > max_filas:
        idx = np.random.default_rng(random_state).choice(len(X), max_filas, replace=False)
        X = X[idx]
        y = None if y is None else y[idx]

    pca = PCA(n_components=2, random_state=random_state)
    coordenadas = {
        "PCA": pca.fit_transform(X),
        "Kernel PCA (RBF)": KernelPCA(n_components=2, kernel="rbf", gamma=gamma).fit_transform(X),
        "t-SNE": TSNE(n_components=2, perplexity=perplexity, random_state=random_state).fit_transform(X),
    }
    var_pca = pca.explained_variance_ratio_

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (metodo, Z) in zip(axs, coordenadas.items()):
        if y is None:
            ax.scatter(Z[:, 0], Z[:, 1], s=8, alpha=0.6)
        else:
            sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="coolwarm", s=8, alpha=0.6)
        titulo = f"{metodo} ({var_pca.sum():.1%} de la varianza)" if metodo == "PCA" else metodo
        ax.set_title(titulo)
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
    if y is not None:
        fig.colorbar(sc, ax=axs, shrink=0.85)
    if title:
        fig.suptitle(title)
    plt.close(fig)
    return fig, {"coordenadas": coordenadas, "varianza_pca": var_pca}


# ==============================================================================
# SVM (Ejercicio 3)
# ==============================================================================
def dibujar_fronteras(model, X, y, ax=None, title=None):
    """
    Dibuja la frontera de decisión de un clasificador SVM ya entrenado sobre datos de 2 variables.

    Recibe:
        model : clasificador ya entrenado (fit). Debe tener decision_function().
        X     : array (n, 2). Los datos originales, sin escalar. La función solo grafica 2 variables.
        y     : array (n,). Etiqueta de cada punto (dos clases).
        ax    : eje de matplotlib donde dibujar. Si es None, se crea una figura nueva.
        title : texto opcional para el título del gráfico.
    Devuelve:
        ax : el eje de matplotlib con el gráfico, para poder seguir editándolo o guardarlo.
    """
    X, y = np.asarray(X), np.asarray(y)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    # Grilla que cubre los datos con un pequeño margen alrededor
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300), np.linspace(y_min, y_max, 300))

    # decision_function devuelve la "distancia con signo" a la frontera: 0 es la frontera, ±1 los bordes
    Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z > 0, levels=[-0.5, 0.5, 1.5], colors=["#D85A30", "#1D9E75"], alpha=0.08)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=[1, 1.8, 1])

    clases = np.unique(y)
    ax.scatter(X[y == clases[0], 0], X[y == clases[0], 1], c="#D85A30", marker="s", s=16,
               edgecolors="k", linewidths=0.3, label=f"Clase {clases[0]}")
    ax.scatter(X[y == clases[1], 0], X[y == clases[1], 1], c="#1D9E75", s=18,
               edgecolors="k", linewidths=0.3, label=f"Clase {clases[1]}")

    # Si el modelo es un Pipeline, el SVC es el último paso. support_ da los índices de los
    # vectores soporte, así que los marcamos sobre los datos originales (sin escalar).
    svc = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(svc, "support_"):
        sv = X[svc.support_]
        ax.scatter(sv[:, 0], sv[:, 1], s=70, facecolors="none", edgecolors="#EF9F27", linewidths=1.2,
                   label=f"Vectores soporte ({len(sv)})")

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def svm_kernels(X, y, kernels=("linear", "poly", "rbf"), C_values=(0.1, 1, 100),
                gamma_values=(0.1, 1, 10), degree=3, coef0=1, scale=True, cv=5,
                semilla_svm=42, guardar_en=None):
    """
    Entrena SVM con distintos kernels y combinaciones de C y gamma sobre datos de 2 variables,
    grafica la frontera de cada combinación y devuelve una tabla resumen. Elige la mejor combinación
    (mayor acierto en validación cruzada; ante empate, menos vectores soporte) y la devuelve entrenada.

    Recibe:
        X, y         : datos con 2 variables (para poder graficar) y etiquetas de las dos clases.
        kernels      : kernels a probar: "linear", "poly", "rbf", "sigmoid".
        C_values     : valores de C a probar (multa).
        gamma_values : valores de gamma a probar (radio de influencia de cada punto; no aplica al lineal).
        degree, coef0: grado y término independiente del kernel polinómico.
        scale        : True para estandarizar las variables dentro de un Pipeline antes de la SVM.
        cv           : cantidad de folds de la validación cruzada estratificada.
        semilla_svm  : semilla para que la validación cruzada sea reproducible.
        guardar_en   : carpeta donde guardar un PNG por kernel (None = no guarda).
    Devuelve:
        resultados     : DataFrame con una fila por combinación (kernel, C, gamma, vectores soporte,
                         acierto en entrenamiento y en validación cruzada).
        figuras        : diccionario {kernel: figura}.
        mejores_params : kernel, C, gamma y acierto en validación cruzada del mejor modelo.
        mejor_modelo   : Pipeline ya entrenado con todos los datos y los mejores hiperparámetros.
    """
    X, y = np.asarray(X), np.asarray(y)
    filas, figuras = [], {}
    modelos = []   # guarda cada modelo entrenado, en el mismo orden que las filas de la tabla
    folds = StratifiedKFold(n_splits=cv, shuffle=True, random_state=semilla_svm)

    for kernel in kernels:
        gammas = [None] if kernel == "linear" else list(gamma_values)   # el lineal no tiene gamma
        # Lineal: una fila con los valores de C. Resto: filas = C, columnas = gamma.
        n_filas, n_cols = (1, len(C_values)) if kernel == "linear" else (len(C_values), len(gammas))
        fig, axs = plt.subplots(n_filas, n_cols, figsize=(3.2 * n_cols, 2.9 * n_filas), squeeze=False)

        for i, C in enumerate(C_values):
            for j, gamma in enumerate(gammas):
                params = {"kernel": kernel, "C": C}
                if gamma is not None:
                    params["gamma"] = gamma
                if kernel == "poly":
                    params.update(degree=degree, coef0=coef0)

                pasos = [("escalado", StandardScaler())] if scale else []
                modelo = Pipeline(pasos + [("svm", SVC(**params))])
                modelo.fit(X, y)          # entrenado con todos los datos
                modelos.append(modelo)

                n_sv = len(modelo[-1].support_)
                acc_train = modelo.score(X, y)
                acc_cv = cross_val_score(modelo, X, y, cv=folds).mean()   # el Pipeline reescala en cada fold

                titulo = f"C={C}" + ("" if gamma is None else f", gamma={gamma}")
                titulo += f"\nSV={n_sv} | entren.={acc_train:.0%} | CV={acc_cv:.0%}"
                ax = axs[0, i] if kernel == "linear" else axs[i, j]
                dibujar_fronteras(modelo, X, y, ax=ax, title=titulo)

                filas.append({"kernel": kernel, "C": C, "gamma": gamma, "n_vectores_soporte": n_sv,
                              "pct_vectores_soporte": round(100 * n_sv / len(y), 1),
                              "acc_entrenamiento": round(acc_train, 3),
                              "acc_validacion_cruzada": round(acc_cv, 3)})

        axs[0, 0].legend(loc="lower left", fontsize=6)
        fig.suptitle(f"Kernel {kernel}", fontsize=11)
        fig.tight_layout()
        if guardar_en is not None:
            fig.savefig(Path(guardar_en) / f"SVM_{kernel}.png", dpi=150)
        figuras[kernel] = fig

    resultados = pd.DataFrame(filas)

    # Mejor modelo: mayor acierto en validación cruzada; ante empate, menos vectores soporte
    ranking = resultados.sort_values(["acc_validacion_cruzada", "n_vectores_soporte"],
                                     ascending=[False, True])
    pos_mejor = ranking.index[0]
    mejor = resultados.loc[pos_mejor]
    mejores_params = {"kernel": mejor["kernel"],
                      "C": float(mejor["C"]),
                      "gamma": None if pd.isna(mejor["gamma"]) else float(mejor["gamma"]),
                      "acc_validacion_cruzada": float(mejor["acc_validacion_cruzada"])}
    mejor_modelo = modelos[pos_mejor]   # ya entrenado con todos los datos dentro del bucle

    return resultados, figuras, mejores_params, mejor_modelo


# ==============================================================================
# Clustering (Ejercicio 6)
# ==============================================================================
def profile_clusters(X, labels, X_espacio=None):
    """
    Describe los grupos de un clustering.

    Recibe:
        X         : tabla original (sin escalar), un DataFrame.
        labels    : etiqueta de grupo de cada fila.
        X_espacio : matriz en la que se hizo el clustering. La silueta debe medirse en ese
                    espacio; si no se pasa, se reconstruye con log(1 + x) y estandarización,
                    la transformación usada en el Ejercicio 6.
    Devuelve:
        perfil         : una fila por grupo con la cantidad de filas y el promedio de cada variable.
        desvio_pct     : cuánto se aparta cada promedio del promedio general, en %.
        silueta_global : coeficiente de silueta medio.
    """
    labels = pd.Series(np.asarray(labels), index=X.index, name="grupo")

    # (a) cantidad de filas y promedio de cada variable por grupo
    perfil = X.groupby(labels).mean()
    n_por_grupo = labels.value_counts().reindex(perfil.index)
    perfil.insert(0, "n_clientes", n_por_grupo.to_numpy())

    # (b) desvío % del promedio del grupo respecto del promedio general
    desvio_pct = (X.groupby(labels).mean() / X.mean() - 1) * 100

    # (c) silueta global, en el mismo espacio del clustering (log1p, como en el Ejercicio 6)
    if X_espacio is None:
        X_espacio = StandardScaler().fit_transform(np.log1p(X))
    sil = silhouette_score(X_espacio, labels)

    return perfil.round(0), desvio_pct.round(0), round(sil, 3)
