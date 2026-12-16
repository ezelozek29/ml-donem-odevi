# %% [markdown]
# # BMM4111 Makine Öğrenmesi — Dönem Ödevi
# ## Bir Veri Kümesi, Üç Problem: Sınıflandırma, Regresyon ve Kümeleme
#
# **Veri kümesi:** Diamonds (≈54.000 pırlanta; ggplot2 R paketi ile açık kaynak olarak dağıtılır, Kaggle'da da "Diamonds" adıyla bulunur).
# Kaynak: https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv
#
# | Görev | Hedef (y) | Hedef türü | X'ten çıkarılanlar |
# |---|---|---|---|
# | Sınıflandırma | `cut` (kesim kalitesi, 5 sınıf) | Kategorik (sıralı) | `cut`, `price` |
# | Regresyon | `price` (USD) | Sürekli sayısal | `price`, `cut` |
# | Kümeleme | — (hedef yok) | Gözetimsiz | `cut`, `price` |
#
# Kural: bir görevin hedefi diğer görevlerde özellik olarak **kullanılmaz**. Bu yüzden `price` sınıflandırmada, `cut` regresyonda yer almaz; kümelemede ikisi de dışarıdadır.
#
# Not: Notebook baştan sona çalıştırıldığında (Colab: *Runtime → Run all*) tüm tablo ve grafikler aynı sayılarla yeniden üretilir (sabit `SEED`).

# %% [markdown]
# ## 0. Kurulum ve yeniden üretilebilirlik

# %%
import os, random, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.model_selection import (train_test_split, StratifiedKFold, KFold,
                                     GridSearchCV, cross_val_score)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score,
                             mean_absolute_percentage_error, silhouette_score)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)   # sürüm uyarıları sonuçları etkilemez

SEED = 42                      # tüm rastgelelik bu tohuma bağlı
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)
N_JOBS = -1

FIG_DIR = "figures"; RES_DIR = "results"
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(RES_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110

def savefig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()

print("Python paketleri:", "numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__)

# %% [markdown]
# ## 1. Veriyi yükleme ve tanıma

# %%
LOCAL = "data/diamonds.csv"
URL = "https://raw.githubusercontent.com/tidyverse/ggplot2/main/data-raw/diamonds.csv"
df_raw = pd.read_csv(LOCAL if os.path.exists(LOCAL) else URL)
print("Boyut (gözlem, sütun):", df_raw.shape)
df_raw.head()

# %% [markdown]
# **Gözlem:** tek bir pırlanta. **Sütunlar:**
#
# | Sütun | Tür | Açıklama |
# |---|---|---|
# | carat | sayısal | ağırlık (1 karat = 0,2 g) |
# | cut | kategorik, sıralı | kesim kalitesi: Fair < Good < Very Good < Premium < Ideal |
# | color | kategorik, sıralı | renk: J (en kötü) … D (en iyi) |
# | clarity | kategorik, sıralı | berraklık: I1 < SI2 < SI1 < VS2 < VS1 < VVS2 < VVS1 < IF |
# | depth | sayısal | toplam derinlik yüzdesi = 2·z/(x+y) |
# | table | sayısal | tepe yüzeyinin en geniş noktaya oranı (%) |
# | x, y, z | sayısal | uzunluk, genişlik, derinlik (mm) |
# | price | sayısal | fiyat (USD) |

# %%
df_raw.info()
df_raw.describe().T.round(3)

# %%
for c in ["cut", "color", "clarity"]:
    print(c, df_raw[c].value_counts().to_dict())

# %% [markdown]
# ### 1.1 Veri kalitesi denetimi
# Eksik (NaN), "gizli eksik" (0 mm boyut), aykırı/tutarsız değer ve tekrar eden satırları sayalım.

# %%
quality = {
    "NaN hücre sayısı": int(df_raw.isna().sum().sum()),
    "Tamamen tekrar eden satır": int(df_raw.duplicated().sum()),
    "x == 0": int((df_raw.x == 0).sum()),
    "y == 0": int((df_raw.y == 0).sum()),
    "z == 0": int((df_raw.z == 0).sum()),
    "y > 20 mm (fiziksel olarak imkânsız)": int((df_raw.y > 20).sum()),
    "z > 20 mm (fiziksel olarak imkânsız)": int((df_raw.z > 20).sum()),
}
# depth sütunu x,y,z'den hesaplanabildiği için tutarlılık kontrolü:
depth_calc = 200 * df_raw.z / (df_raw.x + df_raw.y)
quality["|depth - 2z/(x+y)| > 5 puan (tutarsız)"] = int(((df_raw.depth - depth_calc).abs() > 5).sum())
pd.Series(quality, name="adet").to_frame()

# %%
fig, axes = plt.subplots(1, 4, figsize=(15, 3.2))
for ax, c in zip(axes, ["carat", "y", "z", "table"]):
    sns.boxplot(x=df_raw[c], ax=ax, color="#8fb3d9", fliersize=2)
    ax.set_title(f"{c} (ham veri)")
savefig("01_aykiri_kutu_grafikleri")

# %% [markdown]
# **Temizleme kararları** (bölmeden ÖNCE yapılabilir, çünkü her biri yalnız o satıra bakan, veriden istatistik **öğrenmeyen** kurallardır → sızıntı yaratmaz):
# 1. **Tekrar eden satırlar silinir.** Aynı satır hem eğitimde hem testte olursa model testte "ezberlediği" örneği görür; bu bir sızıntı türüdür.
# 2. **0 mm boyutlar** fiziksel olarak imkânsızdır → `NaN` yapılır (gizli eksik değer).
# 3. **20 mm üstü y/z** (58,9 mm ve 31,8 mm) diğer boyutlarla tutarsız, ölçüm/yazım hatasıdır → `NaN`.
# 4. **depth ile x,y,z tutarsızsa** z'nin hatalı olduğu varsayılır → z `NaN`.
#
# `NaN` değerlerin **doldurulması (medyan)** ise bir istatistik öğrenmeyi gerektirir; bu yüzden pipeline içinde, **yalnız eğitim verisinden** öğrenilir.
# Gerçek ama uç değerler (ör. 5 karatlık taş) silinmez: bunlar hata değil, verinin doğal kuyruğudur; ağaç tabanlı modeller bunlara dayanıklıdır.

# %%
df = df_raw.drop_duplicates().reset_index(drop=True).copy()
for c in ["x", "y", "z"]:
    df.loc[df[c] == 0, c] = np.nan
df.loc[df.y > 20, "y"] = np.nan
df.loc[df.z > 20, "z"] = np.nan
depth_calc = 200 * df.z / (df.x + df.y)
df.loc[(df.depth - depth_calc).abs() > 5, "z"] = np.nan
print("Temizlik sonrası boyut:", df.shape)
print("Eksik değerler:\n", df.isna().sum()[lambda s: s > 0])

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
order_cut = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
sns.countplot(x="cut", data=df, order=order_cut, ax=axes[0], color="#4c72b0")
axes[0].set_title("Sınıflandırma hedefi: cut")
for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height()/len(df):.1%}", (p.get_x()+p.get_width()/2, p.get_height()),
                     ha="center", va="bottom", fontsize=9)
sns.histplot(df.price, bins=60, ax=axes[1], color="#55a868")
axes[1].set_title("Regresyon hedefi: price (sağa çarpık)")
sns.histplot(np.log10(df.price), bins=60, ax=axes[2], color="#c44e52")
axes[2].set_title("log10(price)")
savefig("02_hedef_dagilimlari")

# %%
num_all = ["carat", "depth", "table", "x", "y", "z", "price"]
plt.figure(figsize=(7, 5.5))
sns.heatmap(df[num_all].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.title("Sayısal değişkenler arası korelasyon")
savefig("03_korelasyon")

# %% [markdown]
# ## 2. Ortak deney tasarımı
# * **Tek bölme, üç görev:** Temizlenmiş veri **bir kez** %80 eğitim / %20 test olarak bölünür. Sınıf dağılımı dengesiz olduğundan bölme `cut`'a göre **stratified** yapılır. Aynı indeksler regresyon ve kümelemede de kullanılır.
# * **Test kümesi kilitli:** Model ve hiperparametre seçimi yalnızca eğitim kümesinde **5 katlı çapraz doğrulama** ile yapılır; test kümesi en sonda, seçilen model için **bir kez** kullanılır.
# * **Pipeline:** Doldurma (imputer), kodlama ve ölçekleme bir `Pipeline` içindedir. Böylece CV'nin her katında bu adımlar yalnız o katın eğitim parçasından fit edilir; doğrulama parçası ve test kümesi ön işleme parametrelerine hiç karışmaz.
# * **Kodlama:** `color`, `clarity` (ve kümelemede kullanılmaz ama sınıflandırmada hedef olan `cut`) doğal bir sıraya sahip olduğundan **OrdinalEncoder** ile alan bilgisine uygun sırada (kötü → iyi = 0,1,2,…) kodlanır. Bu, one-hot'a göre daha az boyut üretir ve sıra bilgisini korur.

# %%
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]          # kötü → iyi
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

train_idx, test_idx = train_test_split(
    df.index, test_size=0.20, stratify=df["cut"], random_state=SEED)
train_df, test_df = df.loc[train_idx].copy(), df.loc[test_idx].copy()
print(f"Eğitim: {len(train_df)}  |  Test: {len(test_df)}")
pd.DataFrame({"Eğitim %": train_df.cut.value_counts(normalize=True)[CUT_ORDER].round(4)*100,
              "Test %": test_df.cut.value_counts(normalize=True)[CUT_ORDER].round(4)*100})

# %%
NUM = ["carat", "depth", "table", "x", "y", "z"]
CAT = ["color", "clarity"]
FEATURES = NUM + CAT       # her iki gözetimli görevde aynı 8 özellik (cut ve price hariç)

def make_preprocessor(scale=True):
    """Sayısal: medyan ile doldur (+ isteğe bağlı standartlaştır). Kategorik: sıralı kodla (+ ölçekle).
    Bu nesne her zaman bir Pipeline'ın içinde fit edilir → yalnız eğitim verisinden öğrenir."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    cat_steps = [("encoder", OrdinalEncoder(categories=[COLOR_ORDER, CLARITY_ORDER]))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
        cat_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(num_steps), NUM),
                              ("cat", Pipeline(cat_steps), CAT)])

X_train, X_test = train_df[FEATURES], test_df[FEATURES]

# %% [markdown]
# ## 3. Sınıflandırma — `cut` tahmini
# **Problem:** Gözlem = bir pırlanta. **X** = carat, color, clarity, depth, table, x, y, z (8 özellik). **y** = `cut` (Fair, Good, Very Good, Premium, Ideal).
# y kategoriktir çünkü sonlu sayıda etiketten birini alır; aralarında sıra olsa da değerler arası "mesafe" tanımlı değildir (Ideal − Premium bir sayı değildir).
# `price` X'e alınmaz: hem regresyonun hedefidir, hem de kesim kalitesinden etkilenen bir sonuç değişkenidir.
#
# **Kullanım bağlamı:** Bir kuyumcu/laboratuvar, ölçüm cihazından gelen geometrik ölçümlerle taşın kesim sınıfını otomatik ön-etiketleyebilir.
#
# **Ölçüt seçimi:** Sınıflar dengesiz (Ideal %40, Fair %3). En sık sınıfı söyleyen bir model bile %40 accuracy alır, ama Fair ve Good'u hiç bulamaz. Bu yüzden birincil ölçüt **macro-F1**: her sınıfın F1'i eşit ağırlıkla ortalanır, küçük sınıflardaki başarısızlık gizlenemez.

# %%
y_train_c = train_df["cut"].map({c: i for i, c in enumerate(CUT_ORDER)}).values
y_test_c = test_df["cut"].map({c: i for i, c in enumerate(CUT_ORDER)}).values
cv_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING_C = "f1_macro"

def clf_metrics(y_true, y_pred):
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
            "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
            "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0)}

clf_results = {}   # model adı → dict

# %% [markdown]
# ### 3.1 Baseline: en sık sınıf

# %%
base_c = Pipeline([("prep", make_preprocessor()), ("model", DummyClassifier(strategy="most_frequent"))])
cv_base_c = cross_val_score(base_c, X_train, y_train_c, cv=cv_c, scoring=SCORING_C).mean()
base_c.fit(X_train, y_train_c)
clf_results["Baseline (en sık sınıf)"] = dict(cv=cv_base_c, model=base_c, params="-")
print(f"Baseline CV macro-F1 = {cv_base_c:.4f}")

# %% [markdown]
# ### 3.2 Model 1: Lojistik Regresyon (doğrusal model)
# Ölçeklemeye duyarlıdır → pipeline'da StandardScaler var. `C` (ters düzenlileştirme) CV ile seçilir. `class_weight="balanced"` küçük sınıflara daha fazla ağırlık verip macro-F1'i iyileştirebilir; bu da bir hiperparametre olarak denenir.

# %%
t0 = time.time()
lr_pipe = Pipeline([("prep", make_preprocessor()),
                    ("model", LogisticRegression(max_iter=3000, random_state=SEED))])
lr_grid = GridSearchCV(lr_pipe, {"model__C": [0.01, 0.1, 1, 10, 100, 1000],
                                 "model__class_weight": [None, "balanced"]},
                       cv=cv_c, scoring=SCORING_C, n_jobs=N_JOBS, return_train_score=True)
lr_grid.fit(X_train, y_train_c)
clf_results["Lojistik Regresyon"] = dict(cv=lr_grid.best_score_, model=lr_grid.best_estimator_,
                                         params=lr_grid.best_params_)
print(f"En iyi: {lr_grid.best_params_}  CV macro-F1 = {lr_grid.best_score_:.4f}  ({time.time()-t0:.0f} sn)")

# %% [markdown]
# ### 3.3 Model 2: Random Forest (doğrusal olmayan, ağaç topluluğu)
# Ağaçlar ölçeğe duyarsızdır ama aynı pipeline'ı kullanmak zararsızdır. `max_depth` ve `min_samples_leaf` ağacın karmaşıklığını sınırlar → aşırı uyumu kontrol eder.

# %%
t0 = time.time()
rf_pipe = Pipeline([("prep", make_preprocessor(scale=False)),
                    ("model", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS))])
rf_grid = GridSearchCV(rf_pipe, {"model__max_depth": [10, 20, None],
                                 "model__min_samples_leaf": [1, 5],
                                 "model__class_weight": [None, "balanced"]},
                       cv=cv_c, scoring=SCORING_C, n_jobs=1, return_train_score=True)
rf_grid.fit(X_train, y_train_c)
clf_results["Random Forest"] = dict(cv=rf_grid.best_score_, model=rf_grid.best_estimator_,
                                    params=rf_grid.best_params_)
print(f"En iyi: {rf_grid.best_params_}  CV macro-F1 = {rf_grid.best_score_:.4f}  ({time.time()-t0:.0f} sn)")

# %% [markdown]
# ### 3.4 Model 3: Yapay Sinir Ağı (MLP) — mimari ve düzenlileştirme denemesi
# Çok katmanlı algılayıcı (ReLU, Adam, erken durdurma). Denenenler:
# * **Mimari:** 1 gizli katman (32), 2 katman (64-32), 3 katman (128-64-32)
# * **L2 düzenlileştirme `alpha`:** 1e-4 ve 1e-2
#
# Erken durdurma (`early_stopping=True`) eğitim verisinin %10'unu iç doğrulama olarak ayırır ve doğrulama skoru 10 epoch iyileşmezse durur — bu da aşırı uyuma karşı bir önlemdir. MLP gradyan tabanlı olduğu için **ölçekleme zorunludur**.

# %%
t0 = time.time()
mlp_pipe = Pipeline([("prep", make_preprocessor()),
                     ("model", MLPClassifier(max_iter=300, early_stopping=True, n_iter_no_change=10,
                                             learning_rate_init=1e-3, random_state=SEED))])
mlp_grid = GridSearchCV(mlp_pipe, {"model__hidden_layer_sizes": [(32,), (64, 32), (128, 64, 32)],
                                   "model__alpha": [1e-4, 1e-2]},
                        cv=cv_c, scoring=SCORING_C, n_jobs=N_JOBS, return_train_score=True)
mlp_grid.fit(X_train, y_train_c)
clf_results["Yapay Sinir Ağı (MLP)"] = dict(cv=mlp_grid.best_score_, model=mlp_grid.best_estimator_,
                                            params=mlp_grid.best_params_)
print(f"En iyi: {mlp_grid.best_params_}  CV macro-F1 = {mlp_grid.best_score_:.4f}  ({time.time()-t0:.0f} sn)")

# %%
mlp_cv = pd.DataFrame(mlp_grid.cv_results_)
mlp_cv["mimari"] = mlp_cv["param_model__hidden_layer_sizes"].astype(str)
mlp_cv["alpha"] = mlp_cv["param_model__alpha"].astype(float)
mlp_table = mlp_cv[["mimari", "alpha", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time"]]\
    .rename(columns={"mean_train_score": "CV-eğitim F1", "mean_test_score": "CV-doğrulama F1",
                     "std_test_score": "std", "mean_fit_time": "fit süresi (sn)"}).round(4)
mlp_table.to_csv(f"{RES_DIR}/ann_hiperparametre_siniflandirma.csv", index=False)
mlp_table

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
for a, g in mlp_cv.groupby("alpha"):
    ax.errorbar(g["mimari"], g["mean_test_score"], yerr=g["std_test_score"], marker="o", capsize=4,
                label=f"alpha={a:g}")
ax.set_xlabel("Gizli katman mimarisi"); ax.set_ylabel("CV macro-F1")
ax.set_title("ANN: mimari ve L2 düzenlileştirmenin etkisi (5 katlı CV)")
ax.legend()
savefig("04_ann_mimari_etkisi")

# %% [markdown]
# ### 3.5 Model seçimi ve test kümesinde son değerlendirme
# CV macro-F1'e göre en iyi model seçilir. Tabloda her model için CV, **eğitim** ve **test** değerleri birlikte verilir; eğitim–test farkı aşırı uyumu gösterir.

# %%
rows = []
for name, r in clf_results.items():
    m = r["model"]
    tr = clf_metrics(y_train_c, m.predict(X_train))
    te = clf_metrics(y_test_c, m.predict(X_test))
    r["train"], r["test"] = tr, te
    rows.append({"Model": name, "CV macro-F1": r["cv"], "Eğitim macro-F1": tr["f1_macro"],
                 "Test macro-F1": te["f1_macro"], "Fark (eğitim−test)": tr["f1_macro"] - te["f1_macro"],
                 "Test accuracy": te["accuracy"], "Test precision (macro)": te["precision_macro"],
                 "Test recall (macro)": te["recall_macro"], "Seçilen ayar": str(r["params"])})
clf_table = pd.DataFrame(rows).round(4)
clf_table.to_csv(f"{RES_DIR}/siniflandirma_tablosu.csv", index=False)
clf_table

# %%
best_c_name = max((k for k in clf_results if not k.startswith("Baseline")), key=lambda k: clf_results[k]["cv"])
best_c = clf_results[best_c_name]["model"]
print("CV'ye göre seçilen model:", best_c_name)
y_pred_c = best_c.predict(X_test)
print(classification_report(y_test_c, y_pred_c, target_names=CUT_ORDER, digits=3))
pd.DataFrame(classification_report(y_test_c, y_pred_c, target_names=CUT_ORDER, output_dict=True)).T.round(4)\
  .to_csv(f"{RES_DIR}/siniflandirma_sinif_bazli_rapor.csv")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ConfusionMatrixDisplay.from_predictions(y_test_c, y_pred_c, display_labels=CUT_ORDER, ax=axes[0],
                                        cmap="Blues", colorbar=False, values_format="d")
axes[0].set_title(f"Karmaşıklık matrisi — {best_c_name} (test, adet)")
ConfusionMatrixDisplay.from_predictions(y_test_c, y_pred_c, display_labels=CUT_ORDER, ax=axes[1],
                                        cmap="Blues", colorbar=False, normalize="true", values_format=".2f")
axes[1].set_title("Satıra göre normalize (= sınıf bazlı recall)")
for ax in axes:
    ax.tick_params(axis="x", rotation=30); ax.grid(False)
    ax.set_xlabel("Tahmin edilen sınıf"); ax.set_ylabel("Gerçek sınıf")
savefig("05_karmasiklik_matrisi")

# %%
# Karşılaştırma için tüm modellerin test macro-F1 / eğitim macro-F1 çubuk grafiği
plot_df = clf_table.melt(id_vars="Model", value_vars=["Eğitim macro-F1", "CV macro-F1", "Test macro-F1"],
                         var_name="Küme", value_name="macro-F1")
plt.figure(figsize=(9, 4))
sns.barplot(data=plot_df, x="Model", y="macro-F1", hue="Küme")
plt.xticks(rotation=15); plt.title("Sınıflandırma: eğitim / CV / test macro-F1")
savefig("06_siniflandirma_karsilastirma")

# %% [markdown]
# ## 4. Regresyon — `price` tahmini
# **Problem:** Aynı 8 özellikten (carat, color, clarity, depth, table, x, y, z) pırlantanın **fiyatını (USD)** tahmin etmek. Hedef sürekli bir sayıdır; model her taş için tek bir gerçek sayı üretir.
# `cut` X'e alınmaz, çünkü sınıflandırma görevinin hedefidir.
#
# **Hedef dönüşümü:** Fiyat sağa çarpıktır (326–18.823 USD). Doğrusal model ve sinir ağı için `log(price)` üzerinde eğitilip tahmin geri `exp` ile çevrilir (`TransformedTargetRegressor`). Bu, hataların fiyatla orantılı büyümesini dengeler. Bu dönüşüm parametre öğrenmediği için sızıntı yaratmaz.
#
# **Birincil ölçüt:** RMSE (USD cinsinden, büyük hataları daha çok cezalandırır). MAE, MSE, R² ve MAPE de raporlanır; fiyat hiç sıfıra yakın olmadığından MAPE anlamlıdır.

# %%
y_train_r = train_df["price"].values.astype(float)
y_test_r = test_df["price"].values.astype(float)
cv_r = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING_R = "neg_root_mean_squared_error"

def reg_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "R2": r2_score(y_true, y_pred), "MAPE": mean_absolute_percentage_error(y_true, y_pred) * 100}

def log_target(reg):
    return TransformedTargetRegressor(regressor=reg, func=np.log, inverse_func=np.exp)

reg_results = {}

# %%
# Baseline: eğitim hedefinin ortalaması
base_r = Pipeline([("prep", make_preprocessor()), ("model", DummyRegressor(strategy="mean"))])
cv_base_r = -cross_val_score(base_r, X_train, y_train_r, cv=cv_r, scoring=SCORING_R).mean()
base_r.fit(X_train, y_train_r)
reg_results["Baseline (ortalama)"] = dict(cv=cv_base_r, model=base_r, params="-")
print(f"Baseline CV RMSE = {cv_base_r:.1f} USD")

# %% [markdown]
# ### 4.1 Model 1: Ridge Regresyon (log hedef)
# Doğrusal model, L2 düzenlileştirmeli. `alpha` CV ile seçilir.

# %%
ridge_pipe = Pipeline([("prep", make_preprocessor()), ("model", log_target(Ridge()))])
ridge_grid = GridSearchCV(ridge_pipe, {"model__regressor__alpha": [0.01, 0.1, 1, 10, 100]},
                          cv=cv_r, scoring=SCORING_R, n_jobs=N_JOBS, return_train_score=True)
ridge_grid.fit(X_train, y_train_r)
reg_results["Ridge (log hedef)"] = dict(cv=-ridge_grid.best_score_, model=ridge_grid.best_estimator_,
                                        params=ridge_grid.best_params_)
print(f"En iyi: {ridge_grid.best_params_}  CV RMSE = {-ridge_grid.best_score_:.1f}")

# %% [markdown]
# ### 4.2 Model 2: Random Forest Regresyon

# %%
t0 = time.time()
rfr_pipe = Pipeline([("prep", make_preprocessor(scale=False)),
                     ("model", RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=N_JOBS))])
rfr_grid = GridSearchCV(rfr_pipe, {"model__max_depth": [10, 20, None], "model__min_samples_leaf": [1, 5]},
                        cv=cv_r, scoring=SCORING_R, n_jobs=1, return_train_score=True)
rfr_grid.fit(X_train, y_train_r)
reg_results["Random Forest"] = dict(cv=-rfr_grid.best_score_, model=rfr_grid.best_estimator_,
                                    params=rfr_grid.best_params_)
print(f"En iyi: {rfr_grid.best_params_}  CV RMSE = {-rfr_grid.best_score_:.1f}  ({time.time()-t0:.0f} sn)")

# %% [markdown]
# ### 4.3 Model 3: Yapay Sinir Ağı (MLP Regresör, log hedef)

# %%
t0 = time.time()
mlpr_pipe = Pipeline([("prep", make_preprocessor()),
                      ("model", log_target(MLPRegressor(max_iter=300, early_stopping=True, n_iter_no_change=10,
                                                        random_state=SEED)))])
mlpr_grid = GridSearchCV(mlpr_pipe, {"model__regressor__hidden_layer_sizes": [(32,), (64, 32), (128, 64, 32)],
                                     "model__regressor__alpha": [1e-4, 1e-2]},
                         cv=cv_r, scoring=SCORING_R, n_jobs=N_JOBS, return_train_score=True)
mlpr_grid.fit(X_train, y_train_r)
reg_results["Yapay Sinir Ağı (MLP)"] = dict(cv=-mlpr_grid.best_score_, model=mlpr_grid.best_estimator_,
                                            params=mlpr_grid.best_params_)
print(f"En iyi: {mlpr_grid.best_params_}  CV RMSE = {-mlpr_grid.best_score_:.1f}  ({time.time()-t0:.0f} sn)")
mlpr_cv = pd.DataFrame(mlpr_grid.cv_results_)
mlpr_tab = pd.DataFrame({"mimari": mlpr_cv["param_model__regressor__hidden_layer_sizes"].astype(str),
                         "alpha": mlpr_cv["param_model__regressor__alpha"].astype(str),
                         "CV-eğitim RMSE": (-mlpr_cv["mean_train_score"]).round(1),
                         "CV-doğrulama RMSE": (-mlpr_cv["mean_test_score"]).round(1)})
mlpr_tab.to_csv(f"{RES_DIR}/ann_hiperparametre_regresyon.csv", index=False)
mlpr_tab

# %% [markdown]
# ### 4.4 Sonuç tablosu (eğitim / test)

# %%
rows = []
for name, r in reg_results.items():
    m = r["model"]
    tr = reg_metrics(y_train_r, m.predict(X_train)); te = reg_metrics(y_test_r, m.predict(X_test))
    r["train"], r["test"] = tr, te
    row = {"Model": name, "CV RMSE": round(r["cv"], 1)}
    for k, fmt in [("MAE", "{:.1f}"), ("MSE", "{:.0f}"), ("RMSE", "{:.1f}"), ("R2", "{:.4f}"), ("MAPE", "{:.2f}")]:
        row[k + " (eğitim / test)"] = f"{fmt.format(tr[k])} / {fmt.format(te[k])}"
    row["Seçilen ayar"] = str(r["params"])
    rows.append(row)
reg_table = pd.DataFrame(rows)
reg_table.to_csv(f"{RES_DIR}/regresyon_tablosu.csv", index=False)
reg_table

# %%
best_r_name = min((k for k in reg_results if not k.startswith("Baseline")), key=lambda k: reg_results[k]["cv"])
best_r = reg_results[best_r_name]["model"]
print("CV'ye göre seçilen model:", best_r_name)
y_pred_r = best_r.predict(X_test)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_test_r, y_pred_r, s=4, alpha=0.3, color="#4c72b0")
lim = [0, max(y_test_r.max(), y_pred_r.max()) * 1.02]
axes[0].plot(lim, lim, "r--", lw=1.5, label="mükemmel tahmin (y = ŷ)")
axes[0].set_xlim(lim); axes[0].set_ylim(lim)
axes[0].set_xlabel("Gerçek fiyat (USD)"); axes[0].set_ylabel("Tahmin (USD)")
axes[0].set_title(f"Gerçek – tahmin (test) — {best_r_name}\nR² = {r2_score(y_test_r, y_pred_r):.4f}")
axes[0].legend()
resid = y_test_r - y_pred_r
axes[1].scatter(y_pred_r, resid, s=4, alpha=0.3, color="#55a868")
axes[1].axhline(0, color="r", ls="--")
axes[1].set_xlabel("Tahmin (USD)"); axes[1].set_ylabel("Artık = gerçek − tahmin")
axes[1].set_title("Artık grafiği (test)")
savefig("07_regresyon_gercek_tahmin")

# %%
# Tüm modeller için gerçek-tahmin grafiği (karşılaştırma)
names = list(reg_results)
fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4), sharex=True, sharey=True)
for ax, n in zip(axes, names):
    p = reg_results[n]["model"].predict(X_test)
    ax.scatter(y_test_r, p, s=3, alpha=0.25)
    ax.plot(lim, lim, "r--", lw=1)
    ax.set_title(f"{n}\nRMSE={np.sqrt(mean_squared_error(y_test_r, p)):.0f}", fontsize=10)
    ax.set_xlabel("Gerçek")
axes[0].set_ylabel("Tahmin")
savefig("08_regresyon_tum_modeller")

# %%
# Random Forest özellik önemleri (yorum için)
rf_best = reg_results["Random Forest"]["model"]
imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=NUM + CAT).sort_values()
plt.figure(figsize=(6, 3.5)); imp.plot.barh(color="#8172b2")
plt.title("Random Forest (regresyon) özellik önemleri"); savefig("09_ozellik_onemleri")
imp.sort_values(ascending=False).round(4)

# %% [markdown]
# ## 5. Kümeleme — hedefsiz doğal gruplar
# * **Neden gözetimsiz?** Burada etiket (y) kullanılmaz: `price` ve `cut` tamamen çıkarılır. Algoritma yalnız özellikler arasındaki benzerliğe bakarak grup kurar; karşılaştıracağı "doğru cevap" yoktur. Bu yüzden başarı accuracy ile değil, kümelerin iç tutarlılığı (inertia, silhouette) ve alan açısından anlamlı olup olmadığı ile değerlendirilir.
# * **Neden ölçekleme?** K-Means **Öklid uzaklığı** kullanır. Ölçeklenmemiş veride `color` (0–6) ve `clarity` (0–7) kodları `carat`'tan (≈0,2–5) daha geniş aralıktadır; `table` gibi bir sütun eklenseydi (≈50–70) uzaklığı tek başına o belirlerdi. StandardScaler her özelliği ortalama 0, std 1'e getirerek eşit söz hakkı verir.
# * **Özellik seçimi:** Taşın kendisini tanımlayan **carat, color, clarity** kullanılır (gemolojideki "4C"nin, hedef olan *cut* dışındaki üçü).
#   - `x, y, z` carat ile r ≈ 0,98 korelasyonludur; hepsi birlikte girerse "büyüklük" bilgisi 4 kez sayılır ve kümeleri tek başına belirler (aşağıda karşılaştırma var).
#   - `depth` ve `table` kesimin oranlarıdır, yani doğrudan sınıflandırma hedefi `cut`'ın tanımına aittir; kümelemeyi bu hedeften bağımsız tutmak için çıkarılır.
# * **Veri:** Ölçekleyici ve K-Means eğitim kümesinde fit edilir; test kümesi yalnız kümelerin yeni veriye genellenip genellenmediğini görmek için `predict` ile atanır.

# %%
CLU_NUM, CLU_CAT = ["carat"], ["color", "clarity"]
CLU_FEATURES = CLU_NUM + CLU_CAT
clu_prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), CLU_NUM),
    ("cat", Pipeline([("enc", OrdinalEncoder(categories=[COLOR_ORDER, CLARITY_ORDER])), ("sc", StandardScaler())]), CLU_CAT)])
Z_train = clu_prep.fit_transform(train_df[CLU_FEATURES])     # yalnız eğitimden öğren
Z_test = clu_prep.transform(test_df[CLU_FEATURES])

rng = np.random.RandomState(SEED)
sil_idx = rng.choice(len(Z_train), size=10000, replace=False)   # silhouette O(n²) → 10.000'lik örneklem
K_RANGE = range(2, 11)
inertias, sils = [], []
for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z_train)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Z_train[sil_idx], km.labels_[sil_idx]))
k_table = pd.DataFrame({"k": list(K_RANGE), "inertia": np.round(inertias, 0), "silhouette": np.round(sils, 4)})
k_table.to_csv(f"{RES_DIR}/kumeleme_k_secimi.csv", index=False)
k_table

# %%
K_BEST = int(k_table.loc[k_table.silhouette.idxmax(), "k"])   # silhouette'i en yüksek k
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(K_RANGE), inertias, "o-"); axes[0].set_title("Dirsek yöntemi (inertia)")
axes[0].set_xlabel("k"); axes[0].set_ylabel("Küme içi kareler toplamı")
axes[1].plot(list(K_RANGE), sils, "o-", color="#c44e52"); axes[1].set_title("Silhouette skoru")
axes[1].set_xlabel("k"); axes[1].set_ylabel("ortalama silhouette")
for ax in axes:
    ax.axvline(K_BEST, color="gray", ls=":", label=f"seçilen k={K_BEST}"); ax.legend()
savefig("10_kume_sayisi_secimi")
print("Seçilen k (en yüksek silhouette):", K_BEST)

# %%
# Karşılaştırma: tüm 8 özellik (x,y,z,depth,table dahil) kullanılsaydı?
pre8 = make_preprocessor(scale=True).fit(train_df[FEATURES])
Z8 = pre8.transform(train_df[FEATURES])
cmp = []
for k in K_RANGE:
    lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z8)
    cmp.append({"k": k, "silhouette (8 özellik)": round(silhouette_score(Z8[sil_idx], lab[sil_idx]), 4)})
cmp = pd.DataFrame(cmp).merge(k_table[["k", "silhouette"]].rename(columns={"silhouette": "silhouette (carat+color+clarity)"}))
cmp.to_csv(f"{RES_DIR}/kumeleme_ozellik_karsilastirma.csv", index=False)
cmp

# %% [markdown]
# 8 özellikle en iyi silhouette k=2'de çıkar ve bu iki küme neredeyse yalnızca "küçük taş / büyük taş" ayrımıdır (büyüklük 4 sütunla temsil edildiği için). Seçtiğimiz 3 özellikte ise büyüklük, renk ve berraklık eşit söz hakkına sahiptir ve kümeler daha anlamlı ürün segmentleri verir.

# %%
kmeans = KMeans(n_clusters=K_BEST, n_init=10, random_state=SEED).fit(Z_train)
train_df["küme"] = kmeans.labels_
test_df["küme"] = kmeans.predict(Z_test)
print("Test kümesi silhouette (5.000 örnek):",
      round(silhouette_score(Z_test[:5000], test_df["küme"].values[:5000]), 4))
print("Test kümesinde küme oranları:", test_df["küme"].value_counts(normalize=True).sort_index().round(3).to_dict())

# Kümeleri özelliklerin ORİJİNAL birimleriyle profille
prof = train_df.copy()
prof["color_kod (0=J,6=D)"] = prof["color"].map({c: i for i, c in enumerate(COLOR_ORDER)})
prof["clarity_kod (0=I1,7=IF)"] = prof["clarity"].map({c: i for i, c in enumerate(CLARITY_ORDER)})
profile = prof.groupby("küme").agg(adet=("carat", "size"), carat_ort=("carat", "mean"), carat_medyan=("carat", "median"),
                                   color_kod=("color_kod (0=J,6=D)", "mean"), clarity_kod=("clarity_kod (0=I1,7=IF)", "mean"),
                                   en_sik_color=("color", lambda s: s.mode()[0]),
                                   en_sik_clarity=("clarity", lambda s: s.mode()[0]))
profile["oran %"] = (profile["adet"] / profile["adet"].sum() * 100).round(1)
profile = profile.round(2)
profile.to_csv(f"{RES_DIR}/kume_profilleri.csv")
profile

# %% [markdown]
# **Kümeleme sonrası (post-hoc) bakış:** Kümeleme sırasında `price` ve `cut` kullanılmadı. Kümeler oluştuktan sonra, sadece **yorumlamak** için bu gruplarda fiyat ve kesim dağılımına bakıyoruz. Bu bir başarı ölçütü değildir.

# %%
post = train_df.groupby("küme").agg(ort_fiyat=("price", "mean"), medyan_fiyat=("price", "median"),
                                    ort_depth=("depth", "mean"), ort_table=("table", "mean")).round(1)
post = post.join(pd.crosstab(train_df["küme"], train_df["cut"], normalize="index")[CUT_ORDER].mul(100).round(1))
post.to_csv(f"{RES_DIR}/kume_posthoc_fiyat_kesim.csv")
post

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
s_ = train_df.iloc[sil_idx]
sns.scatterplot(data=s_, x="carat", y=s_["clarity"].map({c: i for i, c in enumerate(CLARITY_ORDER)})
                + rng.uniform(-0.3, 0.3, len(s_)), hue="küme", palette="tab10", s=6, alpha=0.6, ax=axes[0], linewidth=0)
axes[0].set_yticks(range(len(CLARITY_ORDER))); axes[0].set_yticklabels(CLARITY_ORDER)
axes[0].set_ylabel("clarity (titreşimli)"); axes[0].set_xlim(0, 3); axes[0].set_title("Kümeler: carat × clarity")
sns.boxplot(data=train_df, x="küme", y="carat", ax=axes[1], fliersize=1, color="#8fb3d9")
axes[1].set_title("Kümelere göre carat")
ct = pd.crosstab(train_df["küme"], train_df["color"], normalize="index")[COLOR_ORDER[::-1]]
ct.plot.bar(stacked=True, ax=axes[2], colormap="viridis", width=0.8)
axes[2].set_title("Kümelere göre renk dağılımı (D en iyi)"); axes[2].legend(title="color", bbox_to_anchor=(1, 1), fontsize=8)
axes[2].tick_params(axis="x", rotation=0)
savefig("11_kume_profilleri")

# %%
centers = pd.DataFrame(kmeans.cluster_centers_, columns=CLU_FEATURES)
plt.figure(figsize=(6, 0.6 * K_BEST + 1.5))
sns.heatmap(centers, annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Küme merkezleri (standart birim: 0 = genel ortalama)"); plt.ylabel("küme")
savefig("12_kume_merkezleri")

# %% [markdown]
# ## 6. Veri sızıntısı denetimi ve deney tasarımı
# Aşağıdaki hücre, sızıntıya karşı aldığımız önlemleri **koddan doğrular** ve bilinçli bir sızıntı senaryosunun etkisini ölçer.

# %%
# (a) Eğitim ve test indeksleri kesişmiyor mu? Tekrar eden satır kaldı mı?
assert len(set(train_idx) & set(test_idx)) == 0
assert not df.duplicated().any()
# Ham veride tekrar eden satırlar bölmeden önce silinmeseydi kaç tanesi train-test arasında paylaşılırdı?
tr_raw, te_raw = train_test_split(df_raw, test_size=0.2, random_state=SEED)
shared = pd.merge(tr_raw.drop_duplicates(), te_raw.drop_duplicates(), how="inner").shape[0]
print("Tekrarlar silinmeseydi testte eğitimdekinin aynısı olan satır sayısı:", shared)

# (b) Ön işleme parametreleri yalnız eğitimden mi? İmputer medyanı eğitimin medyanına eşit olmalı
fitted_prep = clf_results[best_c_name]["model"].named_steps["prep"]
imp_med = fitted_prep.named_transformers_["num"].named_steps["imputer"].statistics_
print("İmputer medyanları  :", np.round(imp_med, 3))
print("Eğitim medyanları   :", np.round(train_df[NUM].median().values, 3))
print("Tüm veri medyanları :", np.round(df[NUM].median().values, 3))

# %%
# (c) Bilinçli sızıntı senaryosu: sınıflandırmada price'ı X'e eklemek (başka görevin hedefi)
#     ve ölçekleyiciyi bölmeden önce tüm veride fit etmek. Etkisini ölçelim.
leak_feats = FEATURES + ["price"]
leak_pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                               NUM + ["price"]),
                              ("cat", OrdinalEncoder(categories=[COLOR_ORDER, CLARITY_ORDER]), CAT)])
leak_model = Pipeline([("prep", leak_pre), ("model", RandomForestClassifier(
    n_estimators=200, random_state=SEED, n_jobs=N_JOBS, **{k.replace("model__", ""): v
    for k, v in clf_results["Random Forest"]["params"].items()}))])
leak_model.fit(train_df[leak_feats], y_train_c)
f1_leak = f1_score(y_test_c, leak_model.predict(test_df[leak_feats]), average="macro")
f1_clean = clf_results["Random Forest"]["test"]["f1_macro"]
print(f"RF test macro-F1 — temiz: {f1_clean:.4f}  |  price X'e eklenmiş: {f1_leak:.4f}")

# %% [markdown]
# ## 7. Özet

# %%
summary = pd.DataFrame({
    "Görev": ["Sınıflandırma (cut)", "Regresyon (price)", "Kümeleme"],
    "Seçilen yöntem": [best_c_name, best_r_name, f"K-Means, k={K_BEST}"],
    "Baseline (test)": [f"macro-F1 {clf_results['Baseline (en sık sınıf)']['test']['f1_macro']:.3f}",
                        f"RMSE {reg_results['Baseline (ortalama)']['test']['RMSE']:.0f} USD",
                        "—"],
    "Seçilen model (test)": [f"macro-F1 {clf_results[best_c_name]['test']['f1_macro']:.3f}, "
                             f"acc {clf_results[best_c_name]['test']['accuracy']:.3f}",
                             f"RMSE {reg_results[best_r_name]['test']['RMSE']:.0f} USD, "
                             f"R² {reg_results[best_r_name]['test']['R2']:.4f}",
                             f"silhouette {max(sils):.3f}"]})
summary.to_csv(f"{RES_DIR}/ozet.csv", index=False)
summary
