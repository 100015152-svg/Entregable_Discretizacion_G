import os, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore")
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
FIGS_DIR = os.path.join(OUTPUT_DIR, "figs")
os.makedirs(FIGS_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
SEED = 42

# ------------------------------------------------------------------
# 1. CARGA DE DATOS
# ------------------------------------------------------------------
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
DATA_PATH = os.path.join(PROJECT_DIR, "data", "winequality-red.csv")
df = pd.read_csv(DATA_PATH if os.path.exists(DATA_PATH) else URL, sep=";")
print(df.shape, "\nNulos:", df.isna().sum().sum(), "\nDuplicados:", df.duplicated().sum())
df = df.drop_duplicates()

# Elige la clase: multiclase (quality) o binaria (bueno = quality >= 6)
BINARIA = False
y = (df["quality"] >= 6).astype(int).values if BINARIA else df["quality"].values
X_df = df.drop(columns="quality")
X = X_df.values
features = list(X_df.columns)

# ------------------------------------------------------------------
# 2. ANÁLISIS EXPLORATORIO
# ------------------------------------------------------------------
desc = df.describe().T
desc["skew"] = df.skew()
desc.round(3).to_csv(os.path.join(OUTPUT_DIR, "eda_descriptivos.csv"))
print(desc.round(3))

plt.figure(figsize=(6, 4))
sns.countplot(x=df["quality"], color="steelblue")
plt.title("Distribución de la clase (quality)")
plt.tight_layout(); plt.savefig(os.path.join(FIGS_DIR, "01_clase.png"), dpi=150); plt.close()

df.drop(columns="quality").hist(figsize=(13, 9), bins=30, color="steelblue")
plt.suptitle("Histogramas de las variables"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "02_histogramas.png"), dpi=150); plt.close()

fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for ax, f in zip(axes.ravel(), features):
    sns.boxplot(x=df["quality"], y=df[f], ax=ax, color="lightsteelblue")
    ax.set_title(f, fontsize=9)
for ax in axes.ravel()[len(features):]:
    ax.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(FIGS_DIR, "03_boxplots_por_clase.png"), dpi=150); plt.close()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7})
plt.title("Matriz de correlación"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "04_correlacion.png"), dpi=150); plt.close()

corr_q = df.corr()["quality"].drop("quality").sort_values()
plt.figure(figsize=(6, 5)); corr_q.plot.barh(color="steelblue")
plt.title("Correlación de cada variable con quality"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "05_corr_quality.png"), dpi=150); plt.close()

# ------------------------------------------------------------------
# 3. DISCRETIZADOR SUPERVISADO (basado en árbol de decisión, estilo MDL/entropía)
#    Se ajusta SOLO con el entrenamiento de cada fold (dentro del Pipeline).
# ------------------------------------------------------------------
class SupervisedTreeDiscretizer(BaseEstimator, TransformerMixin):
    def __init__(self, max_bins=6, min_samples_leaf=50):
        self.max_bins = max_bins
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        self.cuts_ = []
        for j in range(X.shape[1]):
            t = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=self.max_bins,
                                       min_samples_leaf=self.min_samples_leaf, random_state=0)
            t.fit(X[:, [j]], y)
            th = t.tree_.threshold[t.tree_.feature >= 0]
            self.cuts_.append(np.sort(th))
        return self

    def transform(self, X):
        return np.column_stack([np.digitize(X[:, j], self.cuts_[j]) for j in range(X.shape[1])])

# ------------------------------------------------------------------
# 4. CONFIGURACIONES Y PIPELINES
# ------------------------------------------------------------------
N_BINS = 5
DISC = {
    "Sin discretizar": None,
    "Igual anchura":    lambda: KBinsDiscretizer(N_BINS, encode="ordinal", strategy="uniform"),
    "Igual frecuencia": lambda: KBinsDiscretizer(N_BINS, encode="ordinal", strategy="quantile"),
    "Supervisado (entropía)": lambda: SupervisedTreeDiscretizer(max_bins=6),
}
CLFS = ["1-NN", "3-NN", "J48 (C4.5)", "Naive Bayes", "MLP"]

def build(clf_name, disc_name):
    maker = DISC[disc_name]
    steps = [("disc", maker())] if maker else [("scale", StandardScaler())]
    if clf_name == "1-NN":
        clf = KNeighborsClassifier(1)
    elif clf_name == "3-NN":
        clf = KNeighborsClassifier(3)
    elif clf_name == "J48 (C4.5)":
        clf = DecisionTreeClassifier(criterion="entropy", min_samples_leaf=2, random_state=0)
    elif clf_name == "Naive Bayes":
        clf = CategoricalNB(min_categories=10, alpha=1.0) if maker else GaussianNB()
    else:
        clf = MLPClassifier((20,), max_iter=2000, random_state=0)
    if maker and clf_name in ("1-NN", "3-NN", "MLP"):
        steps.append(("scale2", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)

# ------------------------------------------------------------------
# 5. VALIDACIÓN CRUZADA (5 folds; repetida 3 veces para más robustez)
#    Mismas particiones para todas las configuraciones -> comparación pareada
# ------------------------------------------------------------------
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)

rows, scores = [], {}
for c in CLFS:
    for d in DISC:
        r = cross_validate(build(c, d), X, y, cv=cv, scoring=["accuracy", "f1_macro"], n_jobs=-1)
        scores[(c, d)] = r["test_accuracy"]
        rows.append({"Clasificador": c, "Preproceso": d,
                     "Acc": r["test_accuracy"].mean(), "Acc_sd": r["test_accuracy"].std(),
                     "F1macro": r["test_f1_macro"].mean(), "F1_sd": r["test_f1_macro"].std()})
        print(f"{c:12s} {d:24s} acc={rows[-1]['Acc']:.3f}±{rows[-1]['Acc_sd']:.3f}  f1={rows[-1]['F1macro']:.3f}")

res = pd.DataFrame(rows)
res.round(4).to_csv(os.path.join(OUTPUT_DIR, "resultados_completos.csv"), index=False)

# Tabla acc ± sd
res["Acc_txt"] = res.apply(lambda r: f"{r.Acc*100:.2f} ± {r.Acc_sd*100:.2f}", axis=1)
tabla_txt = res.pivot(index="Clasificador", columns="Preproceso", values="Acc_txt")[list(DISC)].loc[CLFS]
tabla_txt.to_csv(os.path.join(OUTPUT_DIR, "tabla_accuracy.csv")); print("\n", tabla_txt)
tabla_acc = res.pivot(index="Clasificador", columns="Preproceso", values="Acc")[list(DISC)].loc[CLFS]
tabla_f1 = res.pivot(index="Clasificador", columns="Preproceso", values="F1macro")[list(DISC)].loc[CLFS]

# ------------------------------------------------------------------
# 6. TESTS DE SIGNIFICACIÓN (Wilcoxon pareado frente a "Sin discretizar")
# ------------------------------------------------------------------
sig = []
for c in CLFS:
    base = scores[(c, "Sin discretizar")]
    for d in list(DISC)[1:]:
        diff = scores[(c, d)] - base
        try:
            p = wilcoxon(scores[(c, d)], base).pvalue
        except ValueError:
            p = 1.0
        sig.append({"Clasificador": c, "Preproceso": d,
                    "Dif. media (pp)": diff.mean() * 100, "p-valor": p,
                    "Significativo (p<0.05)": p < 0.05})
sig = pd.DataFrame(sig); sig.round(4).to_csv(os.path.join(OUTPUT_DIR, "tests_wilcoxon.csv"), index=False); print("\n", sig.round(4))

dif = sig.pivot(index="Clasificador", columns="Preproceso", values="Dif. media (pp)")[list(DISC)[1:]].loc[CLFS]

# ------------------------------------------------------------------
# 7. GRÁFICAS DE RESULTADOS
# ------------------------------------------------------------------
plt.figure(figsize=(8, 4.5))
sns.heatmap(tabla_acc * 100, annot=True, fmt=".1f", cmap="viridis")
plt.title("Accuracy (%) – CV 5 folds x3"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "06_heatmap_accuracy.png"), dpi=150); plt.close()

plt.figure(figsize=(8, 4.5))
sns.heatmap(dif, annot=True, fmt=".2f", cmap="RdYlGn", center=0)
plt.title("Cambio de accuracy vs. sin discretizar (puntos porcentuales)"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "07_heatmap_diferencias.png"), dpi=150); plt.close()

plt.figure(figsize=(10, 5))
sns.barplot(data=res, x="Clasificador", y="Acc", hue="Preproceso", order=CLFS, hue_order=list(DISC))
plt.ylim(res["Acc"].min() - 0.05, res["Acc"].max() + 0.03)
plt.ylabel("Accuracy"); plt.title("Accuracy por clasificador y preprocesamiento")
plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(FIGS_DIR, "08_barras_accuracy.png"), dpi=150); plt.close()

plt.figure(figsize=(8, 4.5))
sns.heatmap(tabla_f1 * 100, annot=True, fmt=".1f", cmap="magma")
plt.title("F1 macro (%)"); plt.tight_layout()
plt.savefig(os.path.join(FIGS_DIR, "09_heatmap_f1.png"), dpi=150); plt.close()

# Boxplot de las puntuaciones por fold
long = pd.DataFrame([{"Clasificador": c, "Preproceso": d, "Acc": v}
                     for (c, d), arr in scores.items() for v in arr])
plt.figure(figsize=(11, 5))
sns.boxplot(data=long, x="Clasificador", y="Acc", hue="Preproceso", order=CLFS, hue_order=list(DISC))
plt.title("Variabilidad de la accuracy entre folds"); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(FIGS_DIR, "10_boxplot_folds.png"), dpi=150); plt.close()

# ------------------------------------------------------------------
# 8. ILUSTRACIÓN: puntos de corte de cada método en una variable
#    (ajustado con todos los datos SOLO para visualizar, no para evaluar)
# ------------------------------------------------------------------
var = "alcohol"; j = features.index(var)
cuts = {
    "Igual anchura": KBinsDiscretizer(N_BINS, encode="ordinal", strategy="uniform").fit(X).bin_edges_[j][1:-1],
    "Igual frecuencia": KBinsDiscretizer(N_BINS, encode="ordinal", strategy="quantile").fit(X).bin_edges_[j][1:-1],
    "Supervisado (entropía)": SupervisedTreeDiscretizer(max_bins=6).fit(X, y).cuts_[j],
}
fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
for ax, (n, cs) in zip(axes, cuts.items()):
    ax.hist(df[var], bins=40, color="lightsteelblue")
    for cpt in cs: ax.axvline(cpt, color="crimson", ls="--")
    ax.set_title(f"{n} – cortes en '{var}'")
plt.tight_layout(); plt.savefig(os.path.join(FIGS_DIR, "11_cortes_alcohol.png"), dpi=150); plt.close()
print(f"\nListo: resultados CSV en {OUTPUT_DIR} y gráficas en {FIGS_DIR}")