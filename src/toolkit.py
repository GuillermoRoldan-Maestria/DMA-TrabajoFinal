import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.datasets import fetch_openml

from sklearn.base import is_regressor, clone
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, learning_curve
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.inspection import permutation_importance


# Ejercicio 1: Curvas de aprendizaje
def plot_learning_curves(model, X, y, cv=5, scoring="accuracy"):
    train_sizes, tr_scores, va_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=np.linspace(0.1, 1.0, 8), scoring=scoring, n_jobs=-1
    )
    train_error = 1 - tr_scores.mean(axis=1)
    val_error = 1 - va_scores.mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_sizes, train_error, "o-", label="Error de entrenamiento")
    ax.plot(train_sizes, val_error, "s-", label="Error de validación")
    ax.set_title("Curva de aprendizaje")
    ax.set_xlabel("Cantidad de datos de entrenamiento")
    ax.set_ylabel("Error (1 - Score)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# Ejercicio 2: Ventanas deslizantes para series temporales (LSTM)
def crear_ventanas(serie, window=12):
    X, objetivos = [], []
    for i in range(len(serie) - window):
        X.append(serie[i:i + window])
        objetivos.append(serie[i + window])
    return np.array(X), np.array(objetivos)


# Ejercicio 3: Support Vector Machines (pendiente de agregar)


# Ejercicio 4 y 7: Validación cruzada k-fold para clasificación y regresión
def evaluate_model(model, X, y, k=5, random_state=42):
    if is_regressor(model):
        cv = KFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {"RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error", "R2": "r2"}
    else:
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
        scoring = {"Accuracy": "accuracy", "F1": "f1", "AUC": "roc_auc"}

    results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    filas = []
    for metrica in scoring:
        scores = -results[f"test_{metrica}"] if metrica == "RMSE" else results[f"test_{metrica}"]
        filas.append({"Métrica": metrica, "Media": np.mean(scores), "Desvío Std": np.std(scores)})

    return pd.DataFrame(filas).set_index("Métrica")


# Ejercicio 5: Reducción de dimensionalidad y visualización 2D (PCA, Kernel PCA y t-SNE)
def explore_2d(X, y=None, random_state=42):
    X_scaled = StandardScaler().fit_transform(X)
    proyecciones = {
        "PCA": PCA(n_components=2).fit_transform(X_scaled),
        "Kernel PCA (RBF)": KernelPCA(n_components=2, kernel="rbf").fit_transform(X_scaled),
        "t-SNE": TSNE(n_components=2, random_state=random_state).fit_transform(X_scaled),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (nombre, Z) in zip(axes, proyecciones.items()):
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=10)
        ax.set_title(nombre)
        if y is not None:
            fig.colorbar(sc, ax=ax)
    plt.tight_layout()
    return fig


# Ejercicio 6: Perfilado de clusters y coeficiente de silueta
def profile_clusters(X, labels, X_espacio=None):
    labels = pd.Series(np.asarray(labels), index=X.index, name="grupo")
    perfil = X.groupby(labels).mean()
    perfil.insert(0, "n_clientes", labels.value_counts().reindex(perfil.index).to_numpy())
    desvio_pct = (X.groupby(labels).mean() / X.mean() - 1) * 100

    if X_espacio is None:
        X_espacio = StandardScaler().fit_transform(np.log1p(X))
    sil = silhouette_score(X_espacio, labels)

    return perfil.round(0), desvio_pct.round(0), round(sil, 3)


# Ejercicio 7: Importancia de variables por permutación
def explain_model(model, X_test, y_test, scoring="neg_root_mean_squared_error", n_repeats=10, random_state=42):
    perm = permutation_importance(
        model, X_test, y_test, scoring=scoring, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )
    # 
    idx = np.argsort(perm.importances_mean)[-20:]
    nombres = np.array(X_test.columns)[idx]

    fig, ax = plt.subplots(figsize=(8, max(4.8, len(nombres) * 0.32)))
    ax.barh(nombres, perm.importances_mean[idx], xerr=perm.importances_std[idx], capsize=4)
    ax.set_title(f"Importancia por permutación - {model.__class__.__name__}")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()

    ranking = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False)
    return fig, ranking


# Ejercicio 8: Selección de variables con algoritmo genético binario (DEAP)
def select_features_ga(model, X, y, n_pop=20, n_gen=5, cxpb=0.7, mutpb=0.2, k=5, random_state=42):
    from deap import base, creator, tools, algorithms

    random.seed(random_state)
    np.random.seed(random_state)
    X_arr = np.asarray(X)
    n_features = X_arr.shape[1]

    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individuo"):
        creator.create("Individuo", list, fitness=creator.FitnessMax)

    def fitness(individuo):
        mascara = np.array(individuo, dtype=bool)
        if mascara.sum() == 0:
            return (0.0,)
        res = evaluate_model(clone(model), X_arr[:, mascara], y, k=k, random_state=random_state)
        return (float(res.iloc[0]["Media"]),)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individuo, toolbox.attr_bool, n=n_features)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", fitness)
    toolbox.register("mate", tools.cxTwoPoint)
    toolbox.register("mutate", tools.mutFlipBit, indpb=1.0 / n_features)
    toolbox.register("select", tools.selTournament, tournsize=3)

    hof = tools.HallOfFame(1)
    poblacion = toolbox.population(n=n_pop)
    _, logbook = algorithms.eaSimple(poblacion, toolbox, cxpb=cxpb, mutpb=mutpb, ngen=n_gen, halloffame=hof, verbose=False)

    mejor = hof[0]
    mascara = np.array(mejor, dtype=bool)
    return mascara, mejor.fitness.values[0], sum(logbook.select("nevals"))


# Ejercicio 9: Curvas de supervivencia de Kaplan-Meier
def curvas_km(df, duracion, evento, grupo, orden=None, tiempos=(12, 24, 48, 72)):
    from lifelines import KaplanMeierFitter
    from lifelines.plotting import add_at_risk_counts

    orden = orden or sorted(df[grupo].unique())
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ajustes, filas = [], {}

    for g in orden:
        datos = df[df[grupo] == g]
        kmf = KaplanMeierFitter().fit(datos[duracion], event_observed=datos[evento], label=g)
        kmf.plot_survival_function(ax=ax, ci_show=True)
        ajustes.append(kmf)
        fila = kmf.survival_function_at_times(list(tiempos)).to_dict()
        fila["mediana"] = kmf.median_survival_time_
        filas[g] = fila

    add_at_risk_counts(*ajustes, ax=ax, rows_to_show=["At risk"])
    ax.set_xlabel("Antigüedad")
    ax.set_ylabel("Supervivencia estimada")
    ax.set_ylim(0, 1.02)
    plt.tight_layout()

    tabla = pd.DataFrame(filas).T
    tabla.columns = [f"t={c}" if c != "mediana" else c for c in tabla.columns]
    return fig, tabla

# Funciones Adicionales
# Carga de datasets

def cargar_dataset(nombre_archivo, openml_name, data_dir, version="active"):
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