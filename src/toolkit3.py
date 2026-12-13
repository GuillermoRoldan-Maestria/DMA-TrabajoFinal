import base64
import io
import json
import matplotlib
import numpy as np
import pandas as pd
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from sklearn.datasets import load_digits
from sklearn.decomposition import KernelPCA, PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
router = APIRouter(prefix="/api/ej05", tags=["05 - Reducción 2D"])

X, y = load_digits(return_X_y=True)
X_scaled = StandardScaler().fit_transform(X)

def evaluate_model(model, X, y, seed, k=5, metrics=("accuracy", "f1", "roc_auc")):
    """
    Evalúa un modelo con k-fold cross-validation (estratificado si es clasificación).

    Recibe:
        model   : un modelo o un Pipeline de scikit-learn (sin entrenar).
        X, y    : variables explicativas y variable objetivo.
        seed
        k       : cantidad de pliegues (por defecto 5).
        metrics : métricas a calcular, con los nombres que usa scikit-learn.
    Devuelve:
        Un DataFrame con una fila por métrica y dos columnas: media y desvío entre los k pliegues.
    """

    # Si y es entera (clases), usa pliegues estratificados para conservar la proporción
    # de cada clase; si tiene decimales (regresión), usa k-fold común.
    if not np.issubdtype(np.asarray(y).dtype, np.floating):
        cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=k, shuffle=True, random_state=seed)

    # Entrena y evalúa el modelo k veces; cada pliegue funciona una vez como prueba
    resultados = cross_validate(model, X, y, cv=cv, scoring=list(metrics))

    # Resume cada métrica con su media y su desvío entre pliegues
    tabla = pd.DataFrame(
        {m: [resultados[f"test_{m}"].mean(), resultados[f"test_{m}"].std()] for m in metrics},
        index=["media", "desvío"],
    ).T
    return tabla

def graficar_2d(Z, titulo, con_etiquetas=True):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    if con_etiquetas:
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=12, alpha=0.8)
        fig.colorbar(sc, ax=ax, shrink=0.85, label="Dígito")
    else:
        ax.scatter(Z[:, 0], Z[:, 1], s=12, alpha=0.8)

    ax.set_title(titulo)
    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@router.get("/explorar")
def explorar_2d(perplexity: float = 30.0, gamma: float = 0.015, con_etiquetas: bool = True):
    def generador():
        # Paso 1/3: PCA
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        var_ratio = pca.explained_variance_ratio_
        img_pca = graficar_2d(X_pca, f"PCA ({var_ratio.sum():.1%} var.)", con_etiquetas)
        yield f"data: {json.dumps({'paso': 1, 'total': 3, 'metodo': 'pca', 'imagen': img_pca, 'pc1_var': round(float(var_ratio[0]), 4), 'pc2_var': round(float(var_ratio[1]), 4), 'total_var': round(float(var_ratio.sum()), 4)})}\n\n"

        # Paso 2/3: Kernel PCA (RBF)
        kpca = KernelPCA(n_components=2, kernel="rbf", gamma=gamma)
        X_kpca = kpca.fit_transform(X_scaled)
        img_kpca = graficar_2d(X_kpca, f"Kernel PCA (RBF, gamma={gamma})", con_etiquetas)
        yield f"data: {json.dumps({'paso': 2, 'total': 3, 'metodo': 'kpca', 'imagen': img_kpca})}\n\n"

        # Paso 3/3: t-SNE
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        X_tsne = tsne.fit_transform(X_scaled)
        img_tsne = graficar_2d(X_tsne, f"t-SNE (perplexity={perplexity})", con_etiquetas)
        yield f"data: {json.dumps({'paso': 3, 'total': 3, 'metodo': 'tsne', 'imagen': img_tsne})}\n\n"

        yield f"data: {json.dumps({'fin': True})}\n\n"

    return StreamingResponse(
        generador(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


from pathlib import Path
import pandas as pd
from sklearn.datasets import fetch_openml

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
