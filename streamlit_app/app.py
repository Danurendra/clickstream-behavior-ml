import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, classification_report, f1_score

# ─── Config ────────────────────────────────────────────────────
st.set_page_config(
    page_title="Clickstream Purchase Predictor",
    page_icon="🛒", layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>
.main-header{font-size:2rem;font-weight:700;text-align:center;padding:1rem 0 0.3rem;color:#2c3e50}
.sub-header{font-size:.95rem;color:#7f8c8d;text-align:center;margin-bottom:1.5rem}
.predict-buy{background:#d5f5e3;border-radius:12px;padding:1.5rem;text-align:center;border:2px solid #2ecc71}
.predict-no{background:#fadbd8;border-radius:12px;padding:1.5rem;text-align:center;border:2px solid #e74c3c}
.info-box{background:#eaf4fb;border-radius:8px;padding:1rem;border-left:4px solid #3498db;font-size:.9rem}
</style>""", unsafe_allow_html=True)

# ─── Load ───────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    scaler   = joblib.load('../models/scaler.pkl')
    feat_cols= joblib.load('../models/feature_cols.pkl')
    results  = joblib.load('../models/model_results.pkl')
    models   = {
        'Logistic Regression': joblib.load('../models/logistic_regression.pkl'),
        'Decision Tree':       joblib.load('../models/decision_tree.pkl'),
        'Random Forest':       joblib.load('../models/random_forest.pkl'),
        'Gradient Boosting':   joblib.load('../models/gradient_boosting.pkl'),
        'KNN':                 joblib.load('../models/knn.pkl'),
    }
    X_test  = pd.read_csv('../outputs/processed_data/X_test.csv')
    y_test  = pd.read_csv('../outputs/processed_data/y_test.csv').squeeze()
    return scaler, feat_cols, results, models, X_test, y_test

scaler, feat_cols, results, models, X_test, y_test = load_all()

# ─── Label maps ────────────────────────────────────────────────
CATEGORY_MAP  = {1:'Trousers',2:'Skirts',3:'Blouses',4:'Sale'}
PHOTO_MAP     = {1:'Foto berdiri',2:'Foto full body'}
PRICE2_MAP    = {1:'Harga tinggi',2:'Harga normal'}
MONTH_MAP     = {4:'April',5:'May',6:'June',7:'July',8:'August'}
MONTH_R       = {v:k for k,v in MONTH_MAP.items()}

# ─── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Clickstream ML App")
    st.markdown("**Dataset:** E-Shop Clothing 2008")
    st.markdown("---")
    page = st.radio("📌 Halaman", [
        "🤖 Prediksi Pembelian",
        "📈 Perbandingan Model"
    ])
    st.markdown("---")
    st.markdown("### 📦 Dataset")
    st.info("E-Shop Clothing 2008")
    st.info("UCI ML Repository ID: 553")

# ═══════════════════════════════════════════════════════════════
# PAGE 1: PREDIKSI
# ═══════════════════════════════════════════════════════════════
if page == "🤖 Prediksi Pembelian":
    st.markdown('<p class="main-header">🤖 Prediksi Pembelian Real-Time</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Masukkan data sesi pengunjung → prediksi apakah akan terjadi pembelian</p>', unsafe_allow_html=True)

    st.markdown('<div class="info-box">ℹ️ Masukkan <b>ringkasan sesi</b> pengunjung (bukan satu klik). '
                'Contoh: berapa total klik, berapa halaman berbeda dikunjungi, harga rata-rata produk dilihat, dll.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    col_form, col_result = st.columns([1.1, 1])

    with col_form:
        st.subheader("📋 Input Data Sesi")
        with st.form("pred_form"):
            model_choice = st.selectbox("🤖 Model", list(models.keys()))
            st.markdown("---")

            ca, cb = st.columns(2)
            with ca:
                n_clicks         = st.slider("🖱️ Total klik dalam sesi", 1, 80, 5)
                n_pages_visited  = st.slider("📄 Jenis halaman dikunjungi (1–5)", 1, 5, 2)
                month_sel        = st.selectbox("📅 Bulan", list(MONTH_MAP.values()))
                day              = st.slider("📆 Hari", 1, 31, 10)
                country          = st.slider("🌍 Kode negara (1–47)", 1, 47, 15)
            with cb:
                main_cat         = st.selectbox("👗 Kategori utama", list(CATEGORY_MAP.values()))
                avg_price        = st.slider("💰 Rata-rata harga dilihat (PLN)", 10, 200, 45)
                max_price        = st.slider("💎 Harga tertinggi dilihat (PLN)", 10, 250, 70)
                min_price        = st.slider("🏷️ Harga terendah dilihat (PLN)", 10, 150, 25)
                n_colors         = st.slider("🎨 Jumlah warna berbeda dilihat", 1, 14, 3)

            cc, cd = st.columns(2)
            with cc:
                photo_type       = st.selectbox("📸 Tipe foto model", list(PHOTO_MAP.values()))
                n_models         = st.slider("👔 Jumlah model pakaian unik dilihat", 1, 50, 4)
            with cd:
                price2           = st.selectbox("💵 Kategori harga dominan", list(PRICE2_MAP.values()))

            submitted = st.form_submit_button("🔍 Prediksi!", use_container_width=True, type="primary")

    with col_result:
        st.subheader("📊 Hasil Prediksi")
        if submitted:
            # Hitung fitur turunan
            cat_code   = {v:k for k,v in CATEGORY_MAP.items()}[main_cat]
            photo_code = {v:k for k,v in PHOTO_MAP.items()}[photo_type]
            price2_code= {v:k for k,v in PRICE2_MAP.items()}[price2]
            month_code = MONTH_R[month_sel]

            is_weekend       = int(day % 7 >= 5)
            price_range      = max(max_price - min_price, 0)
            is_long_session  = int(n_clicks > 4.0)   # median n_clicks dari training data
            is_high_price    = int(avg_price > 49.0)  # Q75 avg_price dari training data
            exploration_score= n_models / max(n_clicks, 1)

            row = {
                'n_clicks':n_clicks, 'n_pages_visited':n_pages_visited,
                'month':month_code, 'day':day, 'country':country,
                'main_category':cat_code, 'avg_price':avg_price,
                'max_price':max_price, 'min_price':min_price,
                'n_colors_viewed':n_colors, 'photography_type':photo_code,
                'n_clothing_models':n_models, 'price2_mode':price2_code,
                'is_weekend':is_weekend, 'price_range':price_range,
                'is_long_session':is_long_session, 'is_high_price':is_high_price,
                'exploration_score':exploration_score,
            }
            X_input = pd.DataFrame([row])[feat_cols]
            X_scaled = pd.DataFrame(scaler.transform(X_input), columns=feat_cols)

            model = models[model_choice]
            pred  = model.predict(X_scaled)[0]
            prob  = model.predict_proba(X_scaled)[0]

            if pred == 1:
                st.markdown(f"""<div class="predict-buy">
                    <h2>✅ DIPREDIKSI BELI</h2>
                    <h3>Probabilitas: <b>{prob[1]*100:.1f}%</b></h3>
                    <p>Sesi ini kemungkinan berakhir dengan pembelian!</p>
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown(f"""<div class="predict-no">
                    <h2>❌ DIPREDIKSI TIDAK BELI</h2>
                    <h3>Probabilitas beli: <b>{prob[1]*100:.1f}%</b></h3>
                    <p>Sesi ini kemungkinan tidak berakhir dengan pembelian.</p>
                </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(5, 2.5))
            ax.barh(['Tidak Beli','Beli'], [prob[0]*100, prob[1]*100],
                    color=['#e74c3c','#2ecc71'], height=0.5)
            ax.set_xlim(0,100); ax.set_xlabel('Probabilitas (%)')
            ax.set_title(f'Distribusi Probabilitas ({model_choice})', fontweight='bold')
            for i,v in enumerate([prob[0]*100, prob[1]*100]):
                ax.text(v+1, i, f'{v:.1f}%', va='center', fontweight='bold')
            st.pyplot(fig)

            with st.expander("🔍 Detail Input Fitur"):
                st.dataframe(X_input.T.rename(columns={0:'Nilai'}))
        else:
            st.info("👈 Isi form di sebelah kiri dan klik **Prediksi!**")
            st.markdown("""
**Panduan input:**
- **Total klik** = berapa banyak produk dilihat dalam sesi
- **Jenis halaman** = berapa jenis halaman berbeda dikunjungi (1–5)
- **Rata-rata harga** = harga rata-rata produk yang dilihat
- **Model pakaian** = berapa banyak model pakaian berbeda dilihat
""")

# ═══════════════════════════════════════════════════════════════
# PAGE 3: PERBANDINGAN MODEL
# ═══════════════════════════════════════════════════════════════
elif page == "📈 Perbandingan Model":
    st.markdown('<p class="main-header">📈 Perbandingan 5 Model ML</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Evaluasi komprehensif: Accuracy, F1, ROC-AUC, Confusion Matrix</p>', unsafe_allow_html=True)

    st.markdown('<div class="info-box">⚠️ <b>Catatan imbalanced dataset:</b> Dataset ini hanya 6.8% sesi yang beli. '
                'Accuracy tinggi bisa menyesatkan — fokus ke <b>F1-Score</b> dan <b>ROC-AUC</b> untuk evaluasi yang fair.</div>',
                unsafe_allow_html=True)
    st.markdown("")

    # Tabel metrik
    st.subheader("📊 Tabel Perbandingan")
    df_metrics = pd.DataFrame(results).T.astype(float)
    best_model_name = df_metrics['f1'].idxmax()
    st.dataframe(
        df_metrics.style.format("{:.4f}")
                        .highlight_max(axis=0, color='#d5f5e3')
                        .highlight_min(axis=0, color='#fadbd8'),
        use_container_width=True
    )
    st.success(f"🏆 **Model terbaik (F1):** {best_model_name} — F1 = {df_metrics.loc[best_model_name,'f1']:.4f} | AUC = {df_metrics.loc[best_model_name,'roc_auc']:.4f}")

    # Bar chart
    st.subheader("📊 Visualisasi Perbandingan Metrik")
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(df_metrics))
    width = 0.14
    for i, (metric, color) in enumerate(zip(
        ['accuracy','precision','recall','f1','roc_auc'],
        ['#3498db','#2ecc71','#e74c3c','#f39c12','#9b59b6']
    )):
        ax.bar(x + i*width, df_metrics[metric], width, label=metric.upper(), color=color, alpha=0.85)
    ax.set_xticks(x + width*2)
    ax.set_xticklabels(df_metrics.index, rotation=15, ha='right')
    ax.set_ylim(0, 1.1); ax.set_ylabel('Score')
    ax.set_title('Semua Metrik per Model', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right')
    ax.axhline(0.5, color='black', linestyle='--', alpha=0.3, label='Baseline 50%')
    plt.tight_layout(); st.pyplot(fig)

    # ROC
    st.subheader("📉 ROC Curve")
    fig, ax = plt.subplots(figsize=(9, 6))
    for (name, model), color in zip(models.items(),
        ['#3498db','#2ecc71','#e74c3c','#f39c12','#9b59b6']):
        y_prob = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f'{name} (AUC={auc:.3f})')
    ax.plot([0,1],[0,1],'k--', alpha=0.5, label='Random')
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve — Semua Model', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
    plt.tight_layout(); st.pyplot(fig)

    # Confusion matrix + Classification report
    st.subheader(f"🔢 Confusion Matrix & Classification Report — {best_model_name}")
    best_model_obj = models[best_model_name]
    y_pred_best = best_model_obj.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Tidak Beli','Beli'],
                    yticklabels=['Tidak Beli','Beli'])
        ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
        ax.set_title(f'{best_model_name}', fontweight='bold')
        st.pyplot(fig)
    with c2:
        report = classification_report(y_test, y_pred_best,
                                        target_names=['Tidak Beli','Beli'])
        st.code(report, language='text')

    # Feature importance
    if hasattr(best_model_obj, 'feature_importances_'):
        st.subheader(f"🏆 Feature Importance — {best_model_name}")
        fi = pd.Series(best_model_obj.feature_importances_, index=X_test.columns).sort_values()
        fig, ax = plt.subplots(figsize=(10, 6))
        fi.plot(kind='barh', ax=ax, color='#3498db', alpha=0.85)
        ax.set_xlabel('Importance Score')
        ax.set_title('Fitur Paling Berpengaruh pada Prediksi', fontweight='bold')
        plt.tight_layout(); st.pyplot(fig)
