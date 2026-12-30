import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from huggingface_hub import hf_hub_download

# Sayfa yapılandırması
st.set_page_config(
    page_title="E-Ticaret Kohort Analizi ve Müşteri Segmentasyonu",
    page_icon="📊",
    layout="wide"
)

# Hugging Face Repo ve Alt Klasör Bilgisi
HF_REPO_ID = "Anl08By/Cohort_Analysis_Project"
HF_SUBFOLDER = "saved_models_cohort"

# Notebook'taki KMeans (k=3) eğitim sonuçlarına birebir uyumlu segment sözlüğü
CLUSTER_PROFILES = {
    0: {
        "name": "Kayıp / Uykudaki Eski Kohortlar (Hibernating / Churned)",
        "badge": "🔴 Yüksek Kayıp Riski (Cluster 0)",
        "summary": "Son alışverişinin üzerinden uzun süre geçmiş (~469 gün), düşük sipariş sıklığına (~2.14 işlem) ve düşük harcama hacmine (~704 £) sahip eski kohort kitlesi.",
        "action": "Yıl sonu (Kasım-Aralık) mevsimsel geri kazanım kampanyalarıyla hedeflenmeli; yüksek maliyetli reklam bütçesi yerine e-posta/SMS tabanlı hatırlatma kurguları uygulanmalıdır."
    },
    1: {
        "name": "Yakın Dönemli Yeni / Potansiyel Kohortlar (Promising / Recent)",
        "badge": "🟡 Gelişime Açık Ana Kitle (Cluster 1)",
        "summary": "Yakın dönemde aktif işlem yapmış (~74 gün), orta düzey sipariş sıklığına (~5.36 işlem) ve ~1.799 £ ortalama harcamaya sahip en geniş müşteri grubu.",
        "action": "Kohort analizindeki 1. ve 2. ay arası sert müşteri erimesini (churn) aşmak için ilk 30 gün içinde ikinci alışverişe özel indirim kuponu ve çapraz satış önerileri sunulmalıdır."
    },
    2: {
        "name": "Şampiyonlar / Sadık Kurumsal Çekirdek (Champions / VIP B2B)",
        "badge": "🟢 Yüksek Değerli Sadık Kitle (Cluster 2)",
        "summary": "Çok yakın zamanda alışveriş yapmış (~33 gün), çok yüksek tekrarlı sipariş sıklığına (~28.84 işlem) ve yüksek ciro katkısına (~14.037 £) sahip sadık çekirdek müşteri grubu.",
        "action": "Özel müşteri temsilcisi, toptan alım fiyat avantajları, erken erişim ve öncelikli kargo ayrıcalıklarıyla platformda tutulmalıdır."
    }
}

SEGMENT_NAME_MAP = {k: v["name"] for k, v in CLUSTER_PROFILES.items()}


@st.cache_resource(show_spinner="Modeller ve Kohort matrisleri Hugging Face Hub'dan yükleniyor...")
def load_artifacts():
    scaler_path = hf_hub_download(repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER, filename="minmax_scaler.pkl")
    kmeans_path = hf_hub_download(repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER, filename="kmeans_model.pkl")
    pca_path = hf_hub_download(repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER, filename="pca.pkl")
    retention_path = hf_hub_download(repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER, filename="retention_matrix.pkl")
    arpu_path = hf_hub_download(repo_id=HF_REPO_ID, subfolder=HF_SUBFOLDER, filename="arpu_matrix.pkl")

    scaler = joblib.load(scaler_path)
    kmeans = joblib.load(kmeans_path)
    pca = joblib.load(pca_path)
    retention_matrix = joblib.load(retention_path)
    arpu_matrix = joblib.load(arpu_path)

    return scaler, kmeans, pca, retention_matrix, arpu_matrix


st.title("📊 E-Ticaret Müşteri Tutundurma (Cohort Analysis) & RFM Segmentasyonu")
st.markdown(
    "**Online Retail II UCI** veri seti üzerinde gerçekleştirilen uçtan uca **Kohort Tutundurma Analizi** "
    "ve **KMeans (`k = 3`, Silhouette: `0.5971`)** tabanlı müşteri yaşam döngüsü segmentasyon uygulaması."
)

try:
    scaler, kmeans, pca, retention_matrix, arpu_matrix = load_artifacts()
except Exception as e:
    st.error(
        f"Model dosyaları `{HF_REPO_ID}/{HF_SUBFOLDER}` adresinden yüklenirken hata oluştu. "
        f"Lütfen Hugging Face reponuzun Public (Herkese Açık) olduğundan emin olun.\n\n**Detay:** {e}"
    )
    st.stop()

# Sekmeli arayüz
tab1, tab2, tab3 = st.tabs([
    "🔥 Kohort Tutundurma & Gelir Analizi",
    "🎯 Tekil Müşteri Segment Tahmini",
    "📂 Toplu Müşteri Analizi (CSV)"
])

# -------------------------------------------------------------------------
# TAB 1: KOHORT ANALİZİ GÖRSELLEŞTİRMELERİ
# -------------------------------------------------------------------------
with tab1:
    st.subheader("Aylık Müşteri Tutundurma (Retention %) ve Yaşam Döngüsü Metrikleri")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        max_cohorts = st.slider(
            "Gösterilecek Kazanım Kohort Sayısı (Satır)",
            min_value=5,
            max_value=min(25, len(retention_matrix)),
            value=min(15, len(retention_matrix))
        )
    with col_f2:
        max_months = st.slider(
            "Gösterilecek Yaşam Döngüsü Ayı (Cohort Index)",
            min_value=3,
            max_value=min(25, retention_matrix.shape[1]),
            value=min(13, retention_matrix.shape[1])
        )

    # KPI Kartları
    m2_ret = retention_matrix.iloc[:, 1].mean() if retention_matrix.shape[1] > 1 else 0.0
    m6_ret = retention_matrix.iloc[:, 5].mean() if retention_matrix.shape[1] > 5 else 0.0
    m12_ret = retention_matrix.iloc[:, 11].mean() if retention_matrix.shape[1] > 11 else 0.0

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Toplam Kohort Dönemi", f"{len(retention_matrix)} Ay")
    kpi2.metric("2. Ay Ort. Tutundurma", f"%{m2_ret:.1f}")
    kpi3.metric("6. Ay Ort. Tutundurma", f"%{m6_ret:.1f}")
    kpi4.metric("12. Ay Ort. Tutundurma", f"%{m12_ret:.1f}")

    st.markdown("#### 1. Aylık Müşteri Tutundurma Oranı (%) Isı Haritası")
    fig_ret, ax_ret = plt.subplots(figsize=(14, 7))
    sns.heatmap(
        retention_matrix.iloc[:max_cohorts, :max_months],
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0,
        vmax=50,
        ax=ax_ret
    )
    ax_ret.set_xlabel("Kohort Yaşam Döngüsü Ayı (Cohort Index)")
    ax_ret.set_ylabel("Kazanım Ayı (Cohort Month)")
    ax_ret.set_title("Aylık Müşteri Tutundurma Oranı (%)")
    st.pyplot(fig_ret)

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown("#### 2. Yaşam Döngüsü Erime Eğrisi (Retention Curve)")
        mean_ret = retention_matrix.iloc[:, 1:max_months].mean(axis=0)
        fig_curve, ax_curve = plt.subplots(figsize=(7, 4.5))
        ax_curve.plot(mean_ret.index, mean_ret.values, color="crimson", linewidth=2.5, linestyle="--", marker="o")
        ax_curve.set_xlabel("Kohort Yaşam Döngüsü Ayı (2. Aydan İtibaren)")
        ax_curve.set_ylabel("Ortalama Tutundurma (%)")
        ax_curve.set_title("Ortalama Tutundurma Seyri")
        ax_curve.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig_curve)

    with col_g2:
        st.markdown("#### 3. Kohort Bazlı Ortalama Satış Kalemi Geliri (£)")
        fig_arpu, ax_arpu = plt.subplots(figsize=(7, 4.5))
        sns.heatmap(
            arpu_matrix.iloc[:min(10, max_cohorts), :min(10, max_months)],
            annot=True,
            fmt=".1f",
            cmap="OrRd",
            ax=ax_arpu
        )
        ax_arpu.set_xlabel("Cohort Index")
        ax_arpu.set_ylabel("Cohort Month")
        ax_arpu.set_title("Ortalama Satış Kalemi Geliri Isı Haritası")
        st.pyplot(fig_arpu)

# -------------------------------------------------------------------------
# TAB 2: TEKİL MÜŞTERİ RFM SEGMENTASYON TAHMİNİ
# -------------------------------------------------------------------------
with tab2:
    st.subheader("Müşteri RFM Metriklerine Göre Segment Tahmini")
    st.write("Müşterinin son alışveriş zamanı, fatura sıklığı ve toplam harcama tutarını girerek ait olduğu kohort segmentini belirleyin.")

    c1, c2, c3 = st.columns(3)
    with c1:
        recency_val = st.number_input(
            "Recency (Son Alışverişten Geçen Gün)",
            min_value=1,
            max_value=750,
            value=45,
            step=1
        )
    with c2:
        frequency_val = st.number_input(
            "Frequency (Toplam Tekil Fatura Sayısı)",
            min_value=1,
            max_value=250,
            value=6,
            step=1
        )
    with c3:
        monetary_val = st.number_input(
            "Monetary (Toplam Harcama Tutarı - £)",
            min_value=1.0,
            max_value=100000.0,
            value=1850.0,
            step=50.0
        )

    if st.button("Segmenti Tahmin Et", type="primary"):
        input_df = pd.DataFrame([[recency_val, frequency_val, monetary_val]], columns=["Recency", "Frequency", "Monetary"])

        # Eğitimdeki MinMaxScaler sınırlarının dışına taşan aşırı uçlar güvenli aralığa çekilir
        input_clipped = np.clip(input_df.values, scaler.data_min_, scaler.data_max_)
        input_scaled = scaler.transform(pd.DataFrame(input_clipped, columns=["Recency", "Frequency", "Monetary"]))

        cluster_id = int(kmeans.predict(input_scaled)[0])
        pca_coords = pca.transform(input_scaled)[0]
        profile = CLUSTER_PROFILES[cluster_id]

        st.divider()
        st.subheader(f"Tahmin Sonucu: {profile['badge']}")
        st.markdown(f"**Segment Tanımı:** {profile['name']}")
        st.info(f"**Profil Özeti:** {profile['summary']}")
        st.success(f"**Önerilen Pazarlama ve Tutundurma Aksiyonu:** {profile['action']}")

        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Recency", f"{recency_val} Gün")
        m_col2.metric("Frequency", f"{frequency_val} İşlem")
        m_col3.metric("Monetary", f"{monetary_val:,.2f} £")
        m_col4.metric("Ortalama Sepet Tutarı", f"{(monetary_val / frequency_val):,.2f} £")

        st.caption(f"PCA Koordinatları -> PCA1: `{pca_coords[0]:.4f}` | PCA2: `{pca_coords[1]:.4f}`")

# -------------------------------------------------------------------------
# TAB 3: TOPLU MÜŞTERİ SEGMENTASYONU (CSV YÜKLEME)
# -------------------------------------------------------------------------
with tab3:
    st.subheader("CSV Dosyası ile Toplu Müşteri Segmentasyonu")
    st.markdown(
        "Yükleyeceğiniz CSV dosyasında **`Recency`**, **`Frequency`** ve **`Monetary`** sütunlarının bulunması gerekmektedir."
    )

    sample_df = pd.DataFrame({
        "CustomerID": ["12347", "12350", "18283"],
        "Recency": [2, 310, 15],
        "Frequency": [8, 1, 32],
        "Monetary": [4921.53, 334.40, 16450.00]
    })
    st.download_button(
        label="📥 Örnek CSV Şablonunu İndir",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="ornek_musteri_rfm.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader("Müşteri RFM CSV dosyanızı yükleyin", type=["csv"])

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        required_cols = ["Recency", "Frequency", "Monetary"]

        if not all(col in batch_df.columns for col in required_cols):
            st.error(f"Yüklenen dosyada şu sütunlar zorunludur: {required_cols}")
        else:
            features = batch_df[required_cols].copy()
            features_clipped = np.clip(features.values, scaler.data_min_, scaler.data_max_)
            features_scaled = scaler.transform(pd.DataFrame(features_clipped, columns=required_cols))

            preds = kmeans.predict(features_scaled)
            batch_df["Cluster"] = preds.astype(int)
            batch_df["Segment_Adi"] = batch_df["Cluster"].map(SEGMENT_NAME_MAP)

            st.success(f"Toplam **{len(batch_df)}** müşteri başarıyla segmentlere ayrıldı!")
            st.dataframe(batch_df, use_container_width=True)

            dist_counts = batch_df["Segment_Adi"].value_counts().reset_index()
            dist_counts.columns = ["Segment", "Müşteri Sayısı"]
            st.bar_chart(dist_counts.set_index("Segment"))

            st.download_button(
                label="📤 Segmentasyonu Tamamlanmış CSV'yi İndir",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="kohort_segmentasyon_sonuclari.csv",
                mime="text/csv"
            )