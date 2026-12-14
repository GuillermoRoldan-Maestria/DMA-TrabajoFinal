# Informe Ejercicio 10: Pipeline de Machine Learning (Adult y Ames)

Dec 13, 2026 · @Denise

Gradient Boosting fue el modelo elegido en las dos tareas. En Adult (clasificación de ingresos) logró un AUC de 0,9320 en test; en Ames (precio de viviendas), un RMSE de 23.877 USD en test y el mejor RMSE en validación cruzada (27.305 USD), con el menor desvío entre folds de los modelos ajustados.

Se compararon SVM, Random Forest, Gradient Boosting y MLP con un mismo preprocesamiento dentro de un `Pipeline`. Los hiperparámetros se buscaron con `RandomizedSearchCV` y la validación final se hizo con `evaluate_model` (5 folds) y con un 20% de test reservado desde el principio. Todos los procesos aleatorios usan la semilla 196817.

El trabajo se corrió en dos versiones. En la **V1** el SVM usó solo el kernel RBF, el que viene por defecto. En la **V2** la búsqueda del SVM incluyó también el kernel lineal y el polinómico, como en la mini-práctica del Ejercicio 3; el resto quedó igual y dio los mismos resultados. La V2 confirmó la elección de Gradient Boosting: el RBF es el mejor kernel en Ames y en Adult los tres kernels empatan.

## Datos y análisis exploratorio (etapa I)

Los dos datasets se descargan de OpenML con `cargar_dataset` y se guardan en `data/raw/` para no volver a bajarlos.

|  | Adult Income | Ames House Prices |
| --- | --- | --- |
| Tarea | Clasificación: ingreso anual > 50.000 USD | Regresión: precio de venta |
| Filas × columnas | 48.842 × 15 | 1.460 × 81 |
| Columnas con faltantes | 3: occupation (5,75%), workclass (5,73%), native-country (1,75%) | 19, entre ellas PoolQC (99,5%), MiscFeature (96,3%), Alley (93,8%) y LotFrontage (17,7%) |
| Objetivo | 76,1% ≤ 50K y 23,9% > 50K: desbalance de 3,2 a 1 | Media 180.921 USD, entre 34.900 y 755.000; asimetría 1,88 (0,12 con log) |

**Adult.** Los que ganan más de 50K son mayores (44,3 contra 36,9 años), tienen más educación (11,6 contra 9,6 en `education-num`) y mucha más ganancia de capital (4.042 contra 147 USD en promedio). Entre las categóricas, el estado civil marca la mayor diferencia: 44,6% de > 50K entre los casados (Married-civ-spouse) contra 4,5% entre los solteros.

**Ames.** Las variables más asociadas al precio (correlación de Spearman) son la calidad general `OverallQual` (0,81), la superficie habitable `GrLivArea` (0,73), los lugares de garaje `GarageCars` (0,69) y el año de construcción `YearBuilt` (0,65). El barrio (`Neighborhood`) también separa bien los precios. El gráfico de superficie contra precio muestra unas pocas casas muy grandes y baratas, que se apartan del resto.

## Preprocesamiento (etapa II)

Todo lo que aprende de los datos (medianas, modas, medias y desvíos del escalado, categorías del one-hot) va dentro de un `ColumnTransformer` en el `Pipeline`, así que se ajusta solo con los datos de entrenamiento de cada fold. Los pasos fuera del pipeline son reglas fijas que no miran el objetivo ni otras filas.

Esquema común: numéricas con imputación por mediana y `StandardScaler`; categóricas con imputación por moda y `OneHotEncoder(handle_unknown="ignore")`. El parámetro `min_frequency` junta en una sola columna las categorías poco frecuentes.

| Decisión | Adult | Ames |
| --- | --- | --- |
| Columnas que se sacan | `fnlwgt` (peso muestral del censo, no describe a la persona) y `education` (misma información que `education-num`, como texto) | `Id` (número de fila) y `SaleType`, `SaleCondition`, `MoSold`, `YrSold` (se conocen recién al vender) |
| Faltantes con significado | Faltantes de workclass, occupation y native-country como categoría "Sin dato", en lugar de la moda | En 14 columnas el faltante significa que la casa no tiene ese elemento (pileta, garaje, sótano…): se completan con "Ninguno" |
| Recodificaciones | Objetivo a 0/1 (1 = > 50K) | `MSSubClass` pasa de código numérico a categoría; `ExterQual`, `KitchenQual` y `BsmtQual` a escala ordinal de 0 (Ninguno) a 5 (Ex) |
| `min_frequency` | 50 personas | 10 casas |
| Resultado | 12 variables → 74 columnas | 75 variables (36 numéricas, 39 categóricas) → 250 columnas |
| Objetivo | Sin cambios | log(precio) estandarizado con `TransformedTargetRegressor`; las predicciones y métricas vuelven a USD |

**Por qué se transforma el precio.** El EDA mostró que el log baja la asimetría de 1,88 a 0,12. Con el precio crudo, el SVM dio R² = −0,05 (peor que predecir el promedio), porque su margen `epsilon` por defecto (0,1) se medía en dólares. Con log solo, el MLP se volvía inestable en algunos folds; con log y estandarizado, los dos funcionaron (SVM R² = 0,83). Se aplica a los cuatro modelos para que la comparación sea pareja.

**División train/test.** Se reserva un 20% de cada dataset como test, que no se usa para ninguna decisión. En Adult la división es estratificada: 39.073 / 9.769 filas, con 23,9% de > 50K en las dos partes. En Ames: 1.168 / 292 casas.

## Organización del proyecto y toolkit

El proyecto vive en el repositorio `DMA-TrabajoFinal` con la estructura que pide la consigna: `data/raw/` (datos originales), `src/` (funciones reutilizables), `notebooks/` (análisis), `reports/` (tablas y gráficos) y la base de MLflow (`mlflow.db`), donde se registra cada corrida con sus parámetros y métricas. El notebook detecta si corre en Colab o en local y arma las rutas solo.

Las funciones de las mini-prácticas están en `src/toolkit2.py`:

| Función | Origen | Qué hace | Adaptación para este trabajo |
| --- | --- | --- | --- |
| `cargar_dataset` | Proyecto | Lee el CSV de `data/raw/` o lo baja de OpenML | Sin cambios |
| `evaluate_model` | Ejercicios 4 y 7 | Validación cruzada k-fold: media y desvío de las métricas | Elige el tipo de pliegues por el modelo (estratificados si es clasificador); agrega MAE en regresión |
| `explain_model` | Ejercicio 7 | Importancia por permutación sobre el test | Métrica según la tarea (RMSE o AUC); grafica las 15 más importantes; mide por variable original |
| `plot_learning_curves` | Ejercicio 1 | Curva de aprendizaje en vivo, corte por corte | RMSE en regresión; eje automático; pliegues con semilla; devuelve figura y tabla |
| `explore_2d` | Ejercicio 5 | Proyección a 2 dimensiones con PCA, Kernel PCA y t-SNE | Recibe los datos (la original era la app web y solo usaba los dígitos); muestra al azar si hay más de 3.000 filas |
| `dibujar_fronteras` | Ejercicio 3 | Frontera de decisión de un clasificador sobre 2 variables | Sin cambios |
| `svm_kernels` | Ejercicio 3 | Compara kernels, C y gamma sobre 2 variables y elige el mejor | Guarda los gráficos solo si se le indica una carpeta |
| `profile_clusters` | Ejercicio 6 | Perfil de los grupos de un clustering y silueta global | Reconstruye el espacio con log(1 + x), igual que el clustering del ejercicio (antes usaba log) |

Las cuatro primeras se usan en el Ejercicio 10. `explore_2d`, `dibujar_fronteras` y `svm_kernels` trabajan sobre 2 variables o son exploratorias, y `profile_clusters` es para aprendizaje no supervisado: quedan en el toolkit para reutilizarlas en otros problemas, como pide la consigna.

El `src/toolkit.py` original era el código de la aplicación web del ejercicio 5 (importaba FastAPI y cargaba el dataset de dígitos). `evaluate_model` usaba `np`, `StratifiedKFold`, `KFold`, `cross_validate` y `SEMILLA` sin importarlos ni definirlos, y decidía si era clasificación por el tipo de `y`, lo que trataba a `SalePrice` (entero) como clases. Para no pisar el trabajo de un compañero, la versión corregida quedó en `toolkit2.py`; falta unificar los dos archivos en un solo `src/toolkit.py`.

## Modelos, espacios de búsqueda y validación (etapas III y IV)

El trabajo sigue tres pasos para cada dataset:

1. **Baseline:** cada modelo con sus valores por defecto, evaluado con `evaluate_model` (5 folds) sobre el train. Sirve de punto de comparación y para detectar errores antes de una búsqueda costosa: así apareció el problema del SVM con el precio crudo.
2. **Búsqueda:** `RandomizedSearchCV` con 30 combinaciones en Ames y 25 en Adult, 5 folds (estratificados en Adult). Se prefirió a `GridSearchCV` porque, con rangos continuos como C o learning\_rate, las combinaciones al azar cubren mejor el espacio con el mismo costo. Métrica: RMSE en Ames y AUC en Adult, que no depende del umbral y no se engaña con el desbalance.
3. **Validación:** los modelos ajustados se evalúan con `evaluate_model` en el train completo (media y desvío) y una única vez en el test.

En Adult, la búsqueda usó una submuestra estratificada de 15.000 filas del train y el mejor modelo se reentrenó con las 39.073. Con el train completo, la búsqueda del SVM y de Random Forest hubiera llevado horas (Random Forest tardaba unos 35 s por entrenamiento con 39.000 filas).

Espacios de búsqueda. Los rangos de escala multiplicativa se muestrean en escala logarítmica:

| Modelo | Hiperparámetro | Ames | Adult |
| --- | --- | --- | --- |
| SVM | C | 0,1 a 1.000 | 0,01 a 100 |
| SVM | gamma (kernel RBF) | 0,00001 a 0,1 | 0,001 a 1 |
| SVM | epsilon / class\_weight | epsilon 0,01 a 0,5 | None o balanced |
| Random Forest | max\_features | 0,2 · 0,33 · 0,5 · 1,0 | sqrt · 0,1 · 0,2 · 0,3 · 0,5 |
| Random Forest | max\_depth | None · 15 · 30 | None · 10 · 20 · 30 |
| Random Forest | min\_samples\_leaf | 1 · 2 · 4 · 8 | 1 · 2 · 5 · 10 · 20 |
| Random Forest | class\_weight | — | None o balanced\_subsample |
| Gradient Boosting | learning\_rate | 0,01 a 0,2 | 0,01 a 0,2 |
| Gradient Boosting | max\_depth | 2 a 5 | 2 a 6 |
| Gradient Boosting | subsample | 0,5 a 1,0 | 0,5 a 1,0 |
| Gradient Boosting | min\_samples\_leaf | 1 · 3 · 5 · 10 | 1 · 5 · 20 · 50 |
| Gradient Boosting | max\_features | sqrt · 0,3 · 0,5 · None | sqrt · 0,3 · 0,5 · None |
| Gradient Boosting | loss | squared\_error o huber | — |
| MLP | hidden\_layer\_sizes | (64) · (128) · (64, 32) · (128, 64) | (64) · (128) · (64, 32) · (128, 64) |
| MLP | alpha (regularización L2) | 0,0001 a 10 | 0,0001 a 10 |
| MLP | learning\_rate\_init | 0,0001 a 0,01 | 0,0001 a 0,01 |

Random Forest usa 300 árboles fijos, porque más árboles no sobreajustan. Gradient Boosting tiene un techo alto de árboles (2.000 en Ames, 1.000 en Adult) con parada temprana (`n_iter_no_change=20`), así que la búsqueda se concentra en la tasa de aprendizaje y la forma de los árboles. El MLP usa parada temprana (early\_stopping) y hasta 1.000 iteraciones; su regularización alpha es lo más importante en Ames, donde 1.168 casas y 250 columnas lo hacen sobreajustar fácil.

## Resultados (etapas IV y V)

La búsqueda mejoró a los cuatro modelos en las dos tareas, sobre todo a los más sensibles a sus hiperparámetros: el MLP (31%) y el SVM (11%) en Ames, y Random Forest (3%) en Adult.

**Ames: RMSE en USD (menor es mejor)**

| Modelo | Baseline (CV) | Ajustado (CV) | Desvío (CV) | Test | MAE test | R² test |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 27.843 | 27.305 | 4.834 | 23.877 | 14.743 | 0,91 |
| SVM | 31.848 | 28.376 | 9.893 | 19.580 | 12.747 | 0,94 |
| Random Forest | 30.261 | 29.225 | 4.738 | 27.199 | 16.976 | 0,88 |
| MLP | 42.537 | 29.289 | 8.872 | 25.820 | 17.030 | 0,89 |

**Adult: AUC (mayor es mejor)**

| Modelo | Baseline (CV) | Ajustado (CV) | Desvío (CV) | Test | F1 test | Accuracy test |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient Boosting | 0,9201 | 0,9267 | 0,0013 | 0,9320 | 0,722 | 0,877 |
| Random Forest | 0,8911 | 0,9181 | 0,0014 | 0,9251 | 0,695 | 0,870 |
| MLP | 0,9107 | 0,9119 | 0,0017 | 0,9187 | 0,692 | 0,864 |
| SVM | 0,8955 | 0,9074 | 0,0012 | 0,9142 | 0,687 | 0,806 |

Mejores hiperparámetros encontrados:

| Modelo | Ames | Adult |
| --- | --- | --- |
| SVM | C 1,98 · gamma 0,0027 · epsilon 0,031 | C 3,74 · gamma 0,019 · class\_weight balanced |
| Random Forest | max\_features 0,5 · max\_depth 30 · min\_samples\_leaf 1 | max\_features 0,2 · max\_depth 20 · min\_samples\_leaf 2 · class\_weight None |
| Gradient Boosting | learning\_rate 0,033 · max\_depth 4 · subsample 0,79 · min\_samples\_leaf 3 · max\_features 0,5 · loss squared\_error | learning\_rate 0,022 · max\_depth 6 · subsample 0,87 · min\_samples\_leaf 20 · max\_features 0,7 (2.ª búsqueda; 411 árboles) |
| MLP | capas (128, 64) · alpha 0,0031 · learning\_rate\_init 0,0098 | capas (128, 64) · alpha 0,11 · learning\_rate\_init 0,0055 |

**Segunda búsqueda de Gradient Boosting en Adult.** La primera eligió max\_depth = 6, el techo del rango, con learning\_rate 0,013, cerca del piso. Se repitió con max\_depth hasta 10 y learning\_rate desde 0,005, sobre la misma submuestra y los mismos folds. Volvió a elegir 6, ahora en el interior del rango, con un AUC de 0,9218 contra 0,9215: las dos configuraciones son equivalentes y se usó la segunda.

**Lectura de Adult.** El orden es el mismo en CV y en test, y las diferencias son firmes: Gradient Boosting le saca 0,009 de AUC a Random Forest, unas 7 veces el desvío entre folds. El test da un poco mejor que la CV porque el modelo final entrena con 39.073 filas y cada fold con unas 31.000. La accuracy del SVM bajó de 0,856 a 0,806 al usar `class_weight="balanced"`: encuentra más casos de > 50K (F1 de 0,661 a 0,687) a costa de más falsas alarmas.

**Lectura de Ames.** Los cuatro modelos ajustados quedan a menos de 2.000 USD entre sí en CV (de 27.305 a 29.289), una diferencia menor que el desvío entre folds. En el test los cuatro dan mejor que en CV porque el test quedó sin casos extremos: las 4 casas de más de 4.000 pies² (Id 524, 692, 1183 y 1299) cayeron en el train, y el test tiene 4 casas de más de 400.000 USD contra 24 en el train. El SVM, el más afectado por esas casas (su desvío en CV duplica al de los árboles), es el que más mejora en ese test.

**Lectura del MLP.** Es el modelo que más ganó con la búsqueda en Ames: el RMSE bajó de 42.537 a 29.289 USD y el desvío entre folds, de 17.260 a 8.872, gracias a la regularización y a la parada temprana. Aun así queda último en CV. En Adult casi no cambió (AUC de 0,9107 a 0,9119): ya andaba bien por defecto y queda tercero, detrás de los dos ensambles de árboles. En las dos tareas eligió la red más grande del espacio, (128, 64), y en Ames un learning\_rate\_init (0,0098) casi en el techo de 0,01: el óptimo podría estar en redes algo más grandes o tasas más altas, aunque con estos datos tabulares no se esperan ganancias que lo acerquen a Gradient Boosting.

## Versión 2: SVM con kernels

La V2 repitió todo el flujo con un solo cambio: la búsqueda del SVM eligió también el kernel. RF, Gradient Boosting y MLP dieron exactamente los mismos resultados que en la V1, porque sus espacios y semillas no cambiaron.

Cada kernel tiene su propio espacio, porque no todos los hiperparámetros aplican a todos (el lineal no usa gamma). En cada iteración la búsqueda elige uno de los tres al azar; por eso el SVM tuvo más iteraciones: 45 en Ames y 36 en Adult.

| Kernel | Ames (SVR) | Adult (SVC) |
| --- | --- | --- |
| RBF | C 0,1–1.000 · gamma 0,00001–0,1 · epsilon 0,01–0,5 | C 0,01–100 · gamma 0,001–1 · class\_weight |
| Lineal | C 0,001–10 · epsilon 0,01–0,5 | C 0,001–10 · class\_weight |
| Polinómico | grado 2 o 3 · C 0,01–100 · gamma 0,0001–0,01 · coef0 0 o 1 · epsilon 0,01–0,5 | grado 2 o 3 · C 0,01–10 · gamma 0,001–0,1 · coef0 0 o 1 · class\_weight |

Los techos de C y gamma del lineal y el polinómico están acotados porque cada ajuste se vuelve mucho más lento al subirlos: con 12.000 filas de Adult, el polinómico tardó 2 s con C = 1 y 9 s con C = 10.

**Mejor resultado de cada kernel (validación cruzada de la búsqueda)**

| Tarea | Kernel | Resultado en CV | Desvío entre folds | Combinaciones probadas |
| --- | --- | --- | --- | --- |
| Ames (RMSE, USD) | RBF | 28.753 | 7.914 | 12 |
| Ames (RMSE, USD) | Polinómico | 42.053 | 31.549 | 13 |
| Ames (RMSE, USD) | Lineal | 52.246 | 36.698 | 20 |
| Adult (AUC) | Polinómico | 0,9035 | 0,0046 | 10 |
| Adult (AUC) | RBF | 0,9030 | 0,0046 | 11 |
| Adult (AUC) | Lineal | 0,9005 | 0,0035 | 15 |

**Ames: el RBF gana con claridad.** El polinómico y el lineal no solo dan peor: su desvío entre folds es 4 a 5 veces el del RBF, señal de que en algún fold el error se dispara. Lo más probable es que sean las casas extremas: un modelo lineal o polinómico extrapola sin freno para valores fuera de lo común, y la vuelta de log a dólares agranda ese error. El RBF es local: lejos de los datos conocidos, su predicción vuelve hacia el promedio.

**Adult: los tres kernels empatan.** Entre el mejor y el peor hay 0,003 de AUC, menos que el desvío entre folds. La búsqueda eligió el polinómico porque toma el máximo, pero la diferencia con el RBF (0,0005) es ruido. Que el lineal quede tan cerca indica que, con el one-hot de las categóricas, Adult es casi separable con una frontera lineal. El polinómico eligió C = 0,019, cerca del piso de su rango (0,01).

**SVM: V1 contra V2**

|  | Ames V1 (RBF) | Ames V2 (RBF) | Adult V1 (RBF) | Adult V2 (polinómico) |
| --- | --- | --- | --- | --- |
| Hiperparámetros | C 1,98 · gamma 0,0027 · epsilon 0,031 | C 0,68 · gamma 0,0023 · epsilon 0,19 | C 3,74 · gamma 0,019 · balanced | grado 3 · C 0,019 · gamma 0,094 · coef0 1 · balanced |
| Ajustado (CV) | 28.376 ± 9.893 | 28.753 ± 7.914 | 0,9074 ± 0,0012 | 0,9068 ± 0,0014 |
| Test | 19.580 (R² 0,94) | 21.278 (R² 0,93) | AUC 0,9142 · F1 0,687 | AUC 0,9144 · F1 0,678 |

El SVM de la V2 quedó apenas peor en Ames y empatado en Adult. No es que agregar kernels empeore el modelo: con un presupuesto de iteraciones fijo, el RBF tuvo 12 combinaciones en la V2 contra 30 en la V1 (11 contra 25 en Adult), y encontró una algo peor. Es el costo conocido de ampliar el espacio de una búsqueda aleatoria. Lo que aporta la V2 es la justificación: el RBF ya no se usa por ser el valor por defecto, sino porque los otros kernels no lo superan.

## Interpretación (etapa VI)

Se analizó el modelo elegido de cada tarea (Gradient Boosting) con `explain_model` y `plot_learning_curves`. La importancia por permutación se mide en el test: cuánto empeora el modelo al desordenar al azar cada variable original. Los gráficos están en `reports/` y son iguales en las dos versiones, porque Gradient Boosting no cambió.

**Importancia de variables: Ames.** Dos variables dominan: `OverallQual` y `GrLivArea`, que al desordenarse suben el RMSE unos 15.000 USD cada una. Después sigue una cola de variables que aportan entre 500 y 2.000 USD: superficie del sótano (`TotalBsmtSF`), calidad de la cocina (`KitchenQual`), barrio, terreno y garaje. Coincide con el EDA, donde esas dos eran las de mayor correlación con el precio.

![Ames: importancia por permutación de Gradient Boosting](imagenes/importancia_ames.png)

**Importancia de variables: Adult.** Lo más importante es el estado civil (`marital-status`, caída de AUC de 0,068) y la ganancia de capital (`capital-gain`, 0,055), seguidos de la edad y la educación (0,028 y 0,027). También coincide con el EDA. `sex`, `race` y `native-country` aportan casi cero.

![Adult: importancia por permutación de Gradient Boosting](imagenes/importancia_adult.png)

**Cuidado al leer la importancia por permutación.** Cuando dos variables llevan la misma información, desordenar una deja la otra disponible, y las dos aparecen como poco importantes. Así se explican `relationship` en Adult (repite el estado civil: Husband/Wife), y `GarageArea` y `1stFlrSF` en Ames (repiten `GarageCars` y `TotalBsmtSF`). Por la misma razón, que `sex` o `race` aporten casi cero no prueba que el modelo sea neutral respecto de ellas: puede captarlas a través de otras variables como `relationship`.

**Curva de aprendizaje: Ames.** El error de validación baja de unos 43.000 a 28.000 USD y todavía tiene algo de pendiente con las 930 casas de cada fold: más datos ayudarían un poco. La brecha con el error de entrenamiento (unos 15.000 USD) indica que el modelo depende bastante de qué casas le tocan, lo mismo que muestra el desvío entre folds.

![Ames: curva de aprendizaje de Gradient Boosting](imagenes/curva_aprendizaje_ames.png)

**Curva de aprendizaje: Adult.** Las dos curvas quedan casi planas desde unas 17.000 filas, con poca brecha (error de 0,116 en entrenamiento y 0,128 en validación). Más filas no mejorarían el modelo; para mejorar haría falta información nueva. Esto también respalda haber hecho la búsqueda con 15.000 filas: a esa altura la curva ya está casi estable.

![Adult: curva de aprendizaje de Gradient Boosting](imagenes/curva_aprendizaje_adult.png)

## Elección del modelo y pendientes (etapa VII)

**Adult: Gradient Boosting.** Es el mejor en todas las métricas, en CV y en test (AUC 0,9320, F1 0,722, accuracy 0,877), con diferencias muy superiores al desvío entre folds.

**Ames: Gradient Boosting.** Tiene el mejor RMSE en CV (27.305 USD) y, junto con Random Forest, el menor desvío entre folds (4.834 contra 9.893 del SVM). En el test lo superó el SVM (19.580 contra 23.877 USD), pero ese test es una sola muestra de 292 casas sin los casos extremos, y la diferencia es menor que el desvío del SVM entre folds. Para tasar casas nuevas, que pueden ser atípicas, conviene el modelo que rinde parejo. El ganador del test no es automáticamente el mejor modelo.

**La V2 no cambia la elección.** Gradient Boosting dio los mismos resultados en las dos versiones, y el SVM de la V2 no lo alcanza en ninguna tarea (Ames: 28.753 contra 27.305 USD en CV; Adult: 0,9068 contra 0,9267 de AUC en CV).

**Limitaciones:**

- En Ames, la CV y el test dependen mucho de dónde caen unas pocas casas extremas. La documentación original del dataset (De Cock, 2011) recomienda sacar las casas de más de 4.000 pies²; no se hizo, para no cambiar el problema.
- La métrica AUC elige modelos por cómo ordenan a las personas, no por el umbral de decisión. El F1 de todos los modelos de Adult (0,69 a 0,72) podría mejorar eligiendo otro umbral que 0,5.
- Cada resultado viene de una sola división train/test y una sola semilla.

**Pendientes para completar la consigna:**

- [ ] Unificar `src/toolkit.py` y `src/toolkit2.py` en un solo archivo.
- [ ] `README.md` con el propósito y los pasos para correr el pipeline sobre un dataset nuevo.
- [ ] `requirements.txt` con `pip freeze > requirements.txt`.
- [ ] Opcional: rama de Deep Learning y comparación del MLP con una arquitectura moderna.
