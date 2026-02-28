# Müşteri Öneri Sistemi (Customer Recommendation System)

**İşbirlikçi filtreleme (Collaborative Filtering)** ve **içerik tabanlı filtreleme (Content-Based Filtering)** yöntemlerini birleştiren **hibrit bir ürün öneri sistemi**. **FastAPI** ile REST API olarak sunulmaktadır.

Proje, sentetik e-ticaret verileri (kullanıcılar, ürünler, etkileşim olayları) üretir, örtük geri bildirim skorları hesaplar ve üç farklı öneri stratejisini tek bir API üzerinden sunar.

---

## İçindekiler

1. [Proje Yapısı](#proje-yapısı)
2. [Mimari Genel Bakış](#mimari-genel-bakış)
3. [Algoritmalar](#algoritmalar)
4. [Kurulum](#kurulum)
5. [Hızlı Başlangıç](#hızlı-başlangıç)
6. [API Referansı](#api-referansı)
7. [Testleri Çalıştırma](#testleri-çalıştırma)
8. [Konfigürasyon](#konfigürasyon)
9. [Notebook'lar](#notebooklar)

---

## Proje Yapısı

```
customer-recommendation/
│
├── api/                          # FastAPI uygulaması
│   ├── __init__.py
│   ├── main.py                   # Endpoint'ler ve uygulama tanımı
│   └── schemas.py                # Pydantic istek/yanıt modelleri
│
├── src/                          # Çekirdek kütüphane
│   ├── __init__.py
│   ├── config.py                 # Yollar, ağırlıklar, hiper-parametreler
│   ├── data_generation.py        # Sentetik veri üretici
│   ├── feature_engineering.py    # Skor hesaplama ve kullanıcı-ürün matrisi
│   ├── collaborative.py          # Kullanıcı tabanlı ve ürün tabanlı CF
│   ├── content_based.py          # Kategori yakınlığına dayalı içerik filtreleme
│   ├── hybrid_model.py           # CF + içerik ağırlıklı hibrit model
│   ├── evaluation.py             # Precision, Recall, F1, NDCG, MAP, Hit Rate
│   └── utils.py                  # Yardımcı fonksiyonlar (matris yükleme, model kaydetme)
│
├── data/
│   ├── raw/                      # (harici veri için yer tutucu)
│   ├── processed/                # user_item_matrix.csv
│   └── synthetic/                # users.csv, products.csv, events.csv
│
├── models/
│   └── saved_models/             # Kaydedilmiş model dosyaları
│
├── notebooks/                    # Jupyter keşif defterleri
│   ├── 01_data_generation.ipynb
│   ├── 01_demo_recommendation.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling_collaborative.ipynb
│   ├── 04_modeling_content_based.ipynb
│   └── 05_hybrid_model.ipynb
│
├── tests/                        # Pytest test paketi
│   ├── __init__.py
│   ├── test_features.py          # Özellik mühendisliği testleri (8 test)
│   └── test_models.py            # Model ve değerlendirme testleri (26 test)
│
├── requirements.txt
└── README.md
```

---

## Mimari Genel Bakış

```
┌──────────────┐     ┌─────────────────────┐     ┌──────────────────┐
│  Sentetik     │────▶│ Özellik Mühendisliği│────▶│ kullanıcı-ürün   │
│  Veri Üretimi │     │ (örtük skorlar)     │     │ matrisi (CSV)    │
└──────────────┘     └─────────────────────┘     └────────┬─────────┘
                                                          │
                    ┌─────────────────────────────────────┤
                    ▼                                     ▼
          ┌─────────────────┐                   ┌─────────────────┐
          │  İşbirlikçi     │                   │  İçerik Tabanlı │
          │  Filtreleme     │                   │  Filtreleme     │
          │ (kosinüs        │                   │ (kategori       │
          │  benzerliği)    │                   │  yakınlığı)     │
          └────────┬────────┘                   └────────┬────────┘
                   │                                     │
                   └──────────────┬──────────────────────┘
                                  ▼
                         ┌─────────────────┐
                         │  Hibrit Model   │
                         │ (ağırlıklı top.)│
                         └────────┬────────┘
                                  ▼
                         ┌─────────────────┐
                         │  FastAPI REST   │
                         │  API            │
                         └─────────────────┘
```

---

## Algoritmalar

### 1. Kullanıcı Tabanlı İşbirlikçi Filtreleme (User-Based CF)

- Tüm kullanıcı vektörleri arasında **kosinüs benzerliği** hesaplar.
- Hedef kullanıcı için, benzer kullanıcıların puanlarının **ağırlıklı toplamını** alır.
- Yalnızca hedef kullanıcının **henüz etkileşimde bulunmadığı** ürünleri önerir.

### 2. Ürün Tabanlı İşbirlikçi Filtreleme (Item-Based CF)

- Ürün vektörleri arasında **kosinüs benzerliği** hesaplar (transpoze matris).
- Kullanıcının beğendiği her ürün için benzer ürünleri bulur ve orantılı olarak puanlar.

### 3. İçerik Tabanlı Filtreleme (Content-Based)

- Kullanıcının geçmişte etkileşimde bulunduğu **ürün kategorilerini** analiz eder.
- Kullanıcının **tercih ettiği kategorilerden** görülmemiş ürünleri, kategori yakınlık skoruna göre sıralayarak önerir.
- Yeterli veri olmayan (cold-start) kullanıcılar için **popüler ürünlere** geri döner.

### 4. Hibrit Model

- Normalize edilmiş CF skorlarını ve sıralama tabanlı içerik skorlarını birleştirir.
- Ağırlıklı toplam: `skor = CF_WEIGHT × cf_skor + CONTENT_WEIGHT × içerik_skor`
- Varsayılan ağırlıklar: **CF %60**, **İçerik %40** (`src/config.py` dosyasından ayarlanabilir).

### 5. Değerlendirme Metrikleri

| Metrik | Açıklama |
|---|---|
| Precision@K | İlk K önerideki ilgili ürünlerin oranı |
| Recall@K | İlgili ürünlerin ilk K öneride yakalanma oranı |
| F1@K | Precision ve Recall'un harmonik ortalaması |
| NDCG@K | Normalize Edilmiş İndirgenmiş Kümülatif Kazanç (sıralama duyarlı) |
| Hit Rate@K | İlk K öneride en az bir ilgili ürün var mı (0 veya 1) |
| MAP@K | Ortalama Hassasiyet (sıralama duyarlı) |

---

## Kurulum

**Gereksinimler:** Python 3.10+

```bash
# Depoyu klonlayın
git clone <repo-url>
cd customer-recommendation

# (İsteğe bağlı) Sanal ortam oluşturun
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# Bağımlılıkları yükleyin
pip install -r requirements.txt
```

---

## Hızlı Başlangıç

### 1. Sentetik Veri Üretimi

`data/synthetic/` altında `users.csv`, `products.csv` ve `events.csv` dosyalarını oluşturur.

```bash
python src/data_generation.py
```

**Üretilen veriler:**
- 4 segmentte (tech, parent, book_lover, home) **1.000** kullanıcı
- 12 kategoride **180** ürün
- **~15.000** örtük etkileşim olayı (görüntüleme, sepete ekleme, satın alma, istek listesi)

### 2. Kullanıcı-Ürün Matrisini Oluşturma

Örtük geri bildirim skorlarını hesaplar ve `data/processed/user_item_matrix.csv` olarak kaydeder.

```bash
python src/feature_engineering.py
```

**Skor formülü:** `skor = 5 × satın_alma + 3 × sepete_ekleme + 2 × istek_listesi + normalize_kalma_süresi`

### 3. API'yi Başlatma

```bash
uvicorn api.main:app --reload
```

API şu adreste çalışacaktır: **http://127.0.0.1:8000**

İnteraktif dokümantasyon (Swagger): **http://127.0.0.1:8000/docs**

---

## API Referansı

### Genel Endpoint'ler

| Metot | Endpoint | Açıklama |
|-------|----------|----------|
| `GET` | `/` | Ana sayfa – API'nin çalıştığını doğrular |
| `GET` | `/health` | Sağlık kontrolü (kullanıcı/ürün sayıları) |

### Öneri Endpoint'leri

Tüm öneri endpoint'leri aşağıdaki JSON gövdesini kabul eder:

```json
{
  "user_id": 1,
  "top_k": 5
}
```

| Metot | Endpoint | Algoritma |
|-------|----------|-----------|
| `POST` | `/recommend/collaborative` | Kullanıcı tabanlı işbirlikçi filtreleme |
| `POST` | `/recommend/content` | İçerik tabanlı filtreleme (kategori yakınlığı) |
| `POST` | `/recommend/hybrid` | Ağırlıklı hibrit (CF + içerik) |

**Örnek yanıt:**

```json
{
  "user_id": 1,
  "method": "hybrid",
  "recommended_products": [42, 17, 89, 3, 55]
}
```

### Örnek cURL Komutları

```bash
# Sağlık kontrolü
curl http://localhost:8000/health

# Kullanıcı 1 için hibrit öneriler
curl -X POST http://localhost:8000/recommend/hybrid \
  -H "Content-Type: application/json" \
  -d '{"user_id": 1, "top_k": 5}'
```

---

## Testleri Çalıştırma

```bash
python -m pytest tests/ -v
```

**34 test** aşağıdaki alanları kapsar:
- Özellik mühendisliği (kodlama, ölçekleme, matris oluşturma, istatistikler, zaman özellikleri)
- İşbirlikçi filtreleme (kullanıcı tabanlı, ürün tabanlı)
- İçerik tabanlı filtreleme
- Hibrit model
- Tüm değerlendirme metrikleri (Precision, Recall, F1, NDCG, Hit Rate, MAP)

---

## Konfigürasyon

Tüm ayarlanabilir parametreler [`src/config.py`](src/config.py) dosyasında bulunur:

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `N_USERS` | 1000 | Sentetik kullanıcı sayısı |
| `N_PRODUCTS_PER_CATEGORY` | 15 | Kategori başına ürün sayısı |
| `CF_TOP_K` | 5 | Varsayılan öneri sayısı |
| `HYBRID_CF_WEIGHT` | 0.6 | İşbirlikçi filtreleme ağırlığı |
| `HYBRID_CONTENT_WEIGHT` | 0.4 | İçerik tabanlı ağırlık |
| `WEIGHT_PURCHASED` | 5 | Örtük skor: satın alma |
| `WEIGHT_ADDED_TO_CART` | 3 | Örtük skor: sepete ekleme |
| `WEIGHT_WISHLIST` | 2 | Örtük skor: istek listesi |
| `WEIGHT_DWELL_TIME` | 1 | Örtük skor: kalma süresi çarpanı |

---

## Notebook'lar

| Notebook | Amaç |
|---|---|
| `01_data_generation.ipynb` | Sentetik veri üretimi ve keşfi |
| `01_demo_recommendation.ipynb` | Uçtan uca öneri sistemi demosu |
| `02_feature_engineering.ipynb` | Özellik çıkarma ve kullanıcı-ürün matrisi |
| `03_modeling_collaborative.ipynb` | İşbirlikçi filtreleme deneyleri |
| `04_modeling_content_based.ipynb` | İçerik tabanlı filtreleme deneyleri |
| `05_hybrid_model.ipynb` | Hibrit model oluşturma ve değerlendirme |

---

## Lisans

Bu proje eğitim ve demonstrasyon amaçlıdır.
