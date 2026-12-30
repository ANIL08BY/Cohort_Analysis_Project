# 📈 E-Commerce Cohort Analysis & RFM Customer Segmentation

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-cohort-analysis-project.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Cohort_Analysis_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Cohort_Analysis_Project)

**Online Retail II UCI** veri seti üzerinde gerçekleştirilen uçtan uca **Aylık Müşteri Tutundurma (Cohort Retention) Analizi**, **Yaşam Döngüsü Gelir (ARPU) Takibi** ve **KMeans (`k = 3`, Silhouette: `0.5971`)** tabanlı **RFM Müşteri Segmentasyonu** projesidir. Eğitilen modeller ve kohort matrisleri **Hugging Face Model Hub** üzerinden dinamik olarak yüklenmekte ve **Streamlit Cloud** üzerinde canlı olarak çalışmaktadır.

---

## 🔗 Canlı Bağlantılar

- **🚀 Canlı Uygulama (Streamlit):** [https://anil-cohort-analysis-project.streamlit.app/](https://anil-cohort-analysis-project.streamlit.app/)
- **🤗 Model Deposu (Hugging Face):** [https://huggingface.co/Anl08By/Cohort_Analysis_Project/tree/main](https://huggingface.co/Anl08By/Cohort_Analysis_Project/tree/main)
- **💻 Kaynak Kodları (GitHub):** [https://github.com/ANIL08BY/Cohort_Analysis_Project](https://github.com/ANIL08BY/Cohort_Analysis_Project)

---

## 🎯 Projenin Amacı ve Metodoloji

1. **Veri Temizliği & Özellik Mühendisliği:** İptal edilen faturaların (`C` ile başlayanlar), negatif miktar/fiyat kayıtlarının ve eksik müşteri kimliklerinin temizlenmesi; `TotalPrice`, kazanım ayı (`CohortMonth`) ve yaşam döngüsü indeksi (`CohortIndex`) özniteliklerinin türetilmesi.
2. **Kohort Tutundurma & Gelir Matrisleri:** Müşterilerin ilk alışveriş yaptıkları aya göre gruplanarak takip eden aylardaki tutundurma yüzdelerinin (`retention_matrix.pkl`) ve ortalama satış kalemi gelirlerinin (`arpu_matrix.pkl`) ısı haritalarıyla modellenmesi.
3. **Aykırı Değer Baskılama & Ölçeklendirme:** `Recency`, `Frequency` ve `Monetary` metriklerindeki aşırı uç değerlerin grafiksel analiz sonrası IQR/yüzdelik sınırlarıyla baskılanması ve `MinMaxScaler` ile `[0, 1]` aralığına ölçeklenmesi.
4. **Kümeleme & Boyut İndirgeme:** KMeans (`k = 3`), Hierarchical Clustering ve DBSCAN algoritmalarının karşılaştırılması ve `PCA (n_components=2)` ile 2 boyutlu uzayda görselleştirilmesi.

---

## 🧩 Müşteri Segment Profilleri (KMeans `k = 3`)

| Küme          | Segment Tanımı                                   | Davranışsal Profil Özeti                                                                                                   | Önerilen Pazarlama Stratejisi                                                                                    |
| :------------ | :----------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| **Cluster 0** | 🔴 **Kayıp / Uykudaki Eski Kohortlar**           | Uzun süredir alışveriş yapmayan (~469 gün), düşük işlem sıklığına (~2.14) ve düşük harcamaya (~704 £) sahip kitle.         | Düşük maliyetli e-posta/SMS hatırlatmaları ve yıl sonu mevsimsel geri kazanım kampanyaları.                      |
| **Cluster 1** | 🟡 **Yakın Dönemli Yeni / Potansiyel Kohortlar** | Yakın dönemde aktif (~74 gün), orta işlem sıklığına (~5.36) ve ~1.799 £ harcama ortalamasına sahip ana kitle.              | İlk 30-60 gündeki müşteri erimesini (churn) önlemek için ikinci alışverişe özel kupon ve çapraz satış kurguları. |
| **Cluster 2** | 🟢 **Şampiyonlar / Sadık Kurumsal Çekirdek**     | Çok yakın zamanda aktif (~33 gün), yüksek sipariş sıklığına (~28.84) ve yüksek ciro katkısına (~14.037 £) sahip VIP kitle. | Özel müşteri temsilcisi, toptan alım avantajları, erken erişim ve öncelikli kargo ayrıcalıkları.                 |

---

## 🖥️ Streamlit Uygulama Sekmeleri

- **🔥 Kohort Tutundurma & Gelir Analizi:** Dinamik kohort/ay filtreli tutundurma ısı haritası, yaşam döngüsü erime eğrisi (retention curve) ve ortalama gelir ısı haritası.
- **🎯 Tekil Müşteri Segment Tahmini:** Girilen `Recency`, `Frequency` ve `Monetary` değerlerine göre gerçek zamanlı segment tahmini, PCA koordinatları ve aksiyon önerisi.
- **📂 Toplu Müşteri Analizi (CSV):** Çoklu müşteri RFM verilerini içeren CSV dosyalarının toplu olarak segmentlere ayrılması ve sonuçların indirilmesi.

---

## 🛠️ Kullanılan Teknolojiler

- **Dil:** Python 3.12
- **Veri Analizi & Görselleştirme:** `pandas`, `numpy`, `matplotlib`, `seaborn`
- **Makine Öğrenmesi:** `scikit-learn` (`MinMaxScaler`, `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`)
- **Model Serileştirme & Hub:** `joblib`, `huggingface_hub`
- **Web Arayüzü:** `streamlit`

---

## 📂 Proje Dizin Yapısı

```text
Cohort_Analysis_Project/
├── Cohort_Analysis_Project_Solution.ipynb   # Veri ön işleme, kohort analizi ve kümeleme notebook'u
├── app.py                                   # Hugging Face Hub bağlantılı Streamlit uygulaması
├── requirements.txt                         # Ortam bağımlılıkları
├── .gitignore                               # Git hariç tutma kuralları
└── README.md                                # Proje dokümantasyonu
```

_(Eğitilen `minmax_scaler.pkl`, `kmeans_model.pkl`, `pca.pkl`, `retention_matrix.pkl`, `arpu_matrix.pkl`, `hc_model.pkl` ve `dbscan_model.pkl` dosyaları Hugging Face üzerindeki `saved_models_cohort/` dizininde barındırılmaktadır.)_

---

## ⚙️ Yerel Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonlayın
git clone [https://github.com/ANIL08BY/Cohort_Analysis_Project.git](https://github.com/ANIL08BY/Cohort_Analysis_Project.git)
cd Cohort_Analysis_Project

# 2. Gerekli kütüphaneleri yükleyin
pip install -r requirements.txt

# 3. Uygulamayı çalıştırın
streamlit run app.py
```

---

## 👤 Geliştirici

**Anıl Bilgehan YÜZGEÇ**

- **GitHub:** [@ANIL08BY](https://github.com/ANIL08BY)
- **Hugging Face:** [@Anl08By](https://huggingface.co/Anl08By)
