# 🛒 Clickstream Purchase Prediction

Proyek Machine Learning untuk memprediksi apakah sesi pengunjung toko online akan berakhir dengan pembelian, berdasarkan data **clickstream** dari UCI ML Repository.

---

## 📦 Dataset

**UCI ML Repository — E-Shop Clothing 2008 (ID: 553)**
- 165,474 baris klik dari **24,026 sesi** pengunjung
- Toko online pakaian wanita hamil, April–Agustus 2008
- Conversion rate: **6.8%**

> Download dataset dari: https://archive.ics.uci.edu/dataset/553/clickstream+data+for+online+shopping  
> Simpan sebagai `data/e-shop_clothing_2008.csv`

---

## 📁 Struktur Proyek

```
ml_clickstream_project/
│
├── data/
│   └── e-shop_clothing_2008.csv        # Dataset asli (separator ';')
│
├── notebooks/
│   ├── 01_EDA.ipynb                    # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb          # Data cleaning, agregasi, feature engineering
│   ├── 03_Modeling.ipynb               # Multi-model training & evaluasi
│   └── 04_Pipeline_Hypertuning.ipynb   # sklearn Pipeline + GridSearch + RandomizedSearch
│
├── models/                             # Tersimpan otomatis saat notebook dijalankan
│   ├── scaler.pkl
│   ├── feature_cols.pkl
│   ├── logistic_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   ├── knn.pkl
│   └── best_pipeline.pkl
│
├── outputs/
│   ├── plots/                          # Grafik tersimpan otomatis dari notebook
│   └── processed_data/                 # CSV hasil preprocessing (dari notebook 02)
│
├── streamlit_app/
│   └── app.py                          # Dashboard interaktif Streamlit
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Cara Setup

Rekomendasi: Jalankan di venv

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Jalankan notebook (urut!)
```bash
jupyter notebook
```
Urutan wajib: **01 → 02 → 03 → 04**

| Notebook | Butuh | Menghasilkan |
|---|---|---|
| `01_EDA.ipynb` | `data/e-shop_clothing_2008.csv` | Plot EDA |
| `02_Preprocessing.ipynb` | Dataset asli | `X_train/test.csv`, `scaler.pkl`, dll |
| `03_Modeling.ipynb` | Output notebook 02 | Model `.pkl`, plot evaluasi |
| `04_Pipeline_Hypertuning.ipynb` | Output notebook 02 | `best_pipeline.pkl` |

### 3. Jalankan Streamlit App
```bash
cd streamlit_app
streamlit run app.py
```

---

## 🤖 Model & Hasil

| Model | F1-Score | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.4887 | 0.9450 |
| Decision Tree | 0.5422 | 0.9459 |
| Random Forest | 0.6640 | 0.9474 |
| **Gradient Boosting** ⭐ | **0.6795** | **0.9578** |
| KNN | 0.5292 | 0.8717 |

> Dataset **imbalanced** (6.8% beli) → evaluasi fokus ke **F1-Score** & **ROC-AUC**

---

## 📚 Materi yang Dicakup

- ✅ Exploratory Data Analysis (EDA)
- ✅ Agregasi data clickstream (row-level → session-level)
- ✅ Data Cleaning & Feature Engineering
- ✅ Handling Imbalanced Dataset
- ✅ Multi-Model Comparison
- ✅ sklearn Pipeline
- ✅ GridSearchCV & RandomizedSearchCV
- ✅ Streamlit Deployment
