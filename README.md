# BMM4111 Makine Öğrenmesi — Dönem Ödevi

**Bir veri kümesi, üç problem:** sınıflandırma, regresyon ve kümeleme.

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ezelozek29/ml-donem-odevi/blob/main/ML_Donem_Odevi.ipynb)

## Veri kümesi
**Diamonds**: 53.940 pırlanta, 10 sütun (6 sayısal ölçüm, 3 sıralı kategorik özellik, fiyat).
Açık kaynaktır; `ggplot2` R paketiyle dağıtılır, Kaggle'da da "Diamonds" adıyla bulunur.

- Kaynak: https://github.com/tidyverse/ggplot2/blob/main/data-raw/diamonds.csv
- Depoda kopyası var: `data/diamonds.csv`. Dosya yoksa notebook veriyi bu adresten kendisi indirir.

| Görev | Hedef | X'ten çıkarılanlar | Birincil ölçüt |
|---|---|---|---|
| Sınıflandırma | `cut` (5 sınıf) | `cut`, `price` | macro-F1 |
| Regresyon | `price` (USD) | `price`, `cut` | RMSE |
| Kümeleme (K-Means) | hedef yok | `cut`, `price` | silhouette / dirsek |

## Sonuçlar (test kümesi)
| Görev | Baseline | En iyi model (CV ile seçildi) |
|---|---|---|
| Sınıflandırma | en sık sınıf: macro-F1 0,114 | Yapay sinir ağı (MLP 128-64-32): macro-F1 0,781, accuracy 0,789 |
| Regresyon | ortalama: RMSE 3.943 USD | Random Forest: RMSE 518 USD, R² 0,983 |
| Kümeleme | (yok) | K-Means, k=3 (silhouette 0,309) |

Tüm tablolar `results/`, tüm grafikler `figures/` klasöründedir.

## Çalıştırma
**Google Colab:** Yukarıdaki rozete tıklayın, sonra *Runtime → Run all*. Ek kurulum gerekmez.

**Yerel:**
```bash
git clone https://github.com/ezelozek29/ml-donem-odevi.git
cd ml-donem-odevi
pip install -r requirements.txt
jupyter notebook ML_Donem_Odevi.ipynb      # ya da: jupyter nbconvert --to notebook --execute ML_Donem_Odevi.ipynb
```
Tam çalışma 4 çekirdekli bir makinede yaklaşık 8 dakika sürer.

## Deney tasarımı ve sızıntı önlemleri
- Tekrar eden satırlar bölmeden **önce** silinir, böylece aynı satır hem eğitimde hem testte bulunamaz.
- Tek bir %80/%20 bölme yapılır, `cut`'a göre stratified, `random_state=42`. Aynı bölme her üç görevde kullanılır.
- Doldurma, kodlama ve ölçekleme `Pipeline` içindedir. Bu adımlar her CV katında ve son modelde yalnız eğitim verisinden fit edilir.
- Model ve hiperparametre seçimi yalnız eğitim kümesinde 5 katlı CV ile yapılır. Test kümesi en sonda bir kez kullanılır.
- Bir görevin hedefi başka bir görevde özellik olarak kullanılmaz.
- Tüm rastgelelik `SEED = 42` ile sabittir.

## Dosyalar
```
ML_Donem_Odevi.ipynb   çıktılarıyla birlikte ana notebook
ML_Donem_Odevi.py      aynı kodun düz Python (jupytext) sürümü
data/diamonds.csv      veri
figures/               grafikler (PNG)
results/               tablolar (CSV)
requirements.txt
```
