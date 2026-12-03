# Discretización y clasificación de calidad del vino

Práctica de Ciencia de Datos y Aprendizaje Automático. El script compara varios clasificadores con datos sin discretizar y con discretización por igual anchura, igual frecuencia y un método supervisado basado en árboles.

## Estructura

```text
.
├── README.md
├── requirements.txt
├── src/
│   └── Entregable_Discretizacion_G.py
├── data/                 # opcional: CSV local, no versionado
└── outputs/              # resultados generados, no versionados
	├── eda_descriptivos.csv
	├── resultados_completos.csv
	├── tabla_accuracy.csv
	├── tests_wilcoxon.csv
	└── figs/
```

## Requisitos y ejecución

Versiones probadas: **Python 3.12.10** y **scikit-learn 1.9.1**. Desde la raíz del repositorio, instala las dependencias y ejecuta:

```powershell
python -m pip install -r requirements.txt
python .\src\Entregable_Discretizacion_G.py
```

El script usa `data/winequality-red.csv` si está disponible; si no, descarga el conjunto de datos de Wine Quality (red) desde UCI y necesita conexión a Internet. Para utilizar el CSV local, colócalo en `data/` con ese nombre.

Al finalizar, las tablas CSV se guardan en `outputs/` y las once gráficas PNG en `outputs/figs/`. Estos resultados se regeneran al ejecutar el script y están excluidos de Git.
