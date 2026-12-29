<div align="center">

# 🎨 Pedagog AI Vision — Çocuk Çizimlerinden Psikolojik Ön Analiz

### Görüntü İşleme (YOLOv11 + OpenCV) × Çoklu Yapay Zekâ (Google Gemini 2.0 & DeepSeek-V3) Hibrit HTP Analiz Platformu

[![Computer Vision](https://img.shields.io/badge/G%C3%B6r%C3%BCnt%C3%BC_%C4%B0%C5%9Fleme-YOLOv11_%2B_OpenCV-0EA5E9?style=flat-square&logo=opencv&logoColor=white)](#)
[![AI Multi-LLM](https://img.shields.io/badge/Yapay_Zek%C3%A2-Gemini_2.0_%2B_DeepSeek--V3-6366F1?style=flat-square)](#)
[![Streamlit](https://img.shields.io/badge/Web_UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Classes](https://img.shields.io/badge/E%C4%9Fitilmi%C5%9F_Model-13_%C3%96zel_HTP_S%C4%B1n%C4%B1f%C4%B1-22C55E?style=flat-square)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

<p>
  <a href="#-proje-hakkında-görüntü-işleme--yapay-zekâ">Proje Hakkında</a> •
  <a href="#-canlı-uygulama-ekran-görüntüleri">Ekran Görüntüleri</a> •
  <a href="#-görüntü-işleme-ve-yapay-zekâ-boru-hattı">Mimari Akış</a> •
  <a href="#-13-özel-eğitilmiş-yolo-sınıfı-ve-htp-kuralları">13 Sınıf & HTP Kuralları</a> •
  <a href="#-kurulum-ve-çalıştırma">Kurulum</a> •
  <a href="#-etik-ve-klinik-sorumluluk-reddi">Etik Not</a>
</p>

<img src="docs/screenshots/02_goruntu_isleme_htp_izgara_yolo.png" alt="Pedagog AI Vision OpenCV 3x3 HTP Izgara ve YOLOv11 Canlı Tespitleri" width="96%"/>

</div>

---

## 🎯 Proje Hakkında (Görüntü İşleme × Yapay Zekâ)

**Pedagog AI Vision**, çocuk çizimlerinin **HTP (House–Tree–Person / Ev–Ağaç–İnsan)** projektif değerlendirme yaklaşımıyla veri odaklı ön incelemesini yapmak için **Bilgisayarlı Görü (Computer Vision / Görüntü İşleme)** ve **Üretken Yapay Zekâ (Multi-LLM)** teknolojilerini tek bir Streamlit web platformunda birleştiren disiplinlerarası bir yapay zekâ projesidir.

Proje iki güçlü teknik sütun üzerine kuruludur:

1. **👁️ Görüntü İşleme (Computer Vision) Katmanı — YOLOv11 & OpenCV:**
   - Çocuk çizimleri üzerinde özel olarak eğitilmiş **`best.pt` (YOLOv11 Detect)** derin öğrenme modeli, çizimdeki **13 farklı HTP ve duygu sembolünü** (`ev`, `agac`, `aile`, `gunes`, `bulut`, `cicek`, `araba`, `ay`, `yildiz`, `gulen_yuz`, `kizgin_yuz`, `korkmus_yuz`, `uzgun_yuz`) sınırlayıcı kutular (bounding boxes) ve güven skorlarıyla tespit eder.
   - **OpenCV (`cv2`)** ile çizim üzerine **3×3 psikolojik konum ızgarası** çizilir; her tespit edilen nesnenin ağırlık merkezi `(cx, cy)` ve piksel alan oranı (`box_area / img_area`) matematiksel olarak hesaplanarak yapılandırılmış teknik verilere dönüştürülür.

2. **🤖 Yapay Zekâ (Multi-LLM) Katmanı — Google Gemini 2.0 & DeepSeek-V3:**
   - Görüntü işleme katmanından çıkarılan objektif konum (`Sol/Merkez/Sağ × Üst/Orta/Alt`) ve boyut (`Çok Küçük → Büyük`) metrikleri, HTP değerlendirme kurallarıyla zenginleştirilmiş bir sistem istemine (prompt) dönüştürülür.
   - **Google Gemini 2.0 Flash** ve **DeepSeek-V3** modelleri paralel çalıştırılarak ebeveynler ve uzmanlar için 3 maddelik karşılaştırmalı psikolojik ön içgörü raporları üretilir.

---

## 📸 Canlı Uygulama Ekran Görüntüleri

Aşağıdaki görseller, eğitilmiş **`best.pt` (YOLOv11)** modeli ve **OpenCV 3×3 ızgara** motorunun örnek bir çocuk çizimi (`1152×864`) üzerinde gerçekleştirdiği gerçek tespitlerle (**8 nesne**, en yüksek güven skoru **%90.5**) üretilmiştir.

### 1. Ana Ekran ve Çizim Yükleme Arayüzü
Modern gradyan tasarımlı Streamlit arayüzünde çocuk çizimi (`JPG/PNG/JPEG`) sürükle-bırak ile yüklenir ve tek tıkla görüntü işleme + AI analizi başlatılır.

<img src="docs/screenshots/01_ana_ekran_yukleme.png" alt="Pedagog AI Vision Ana Ekran ve Çizim Yükleme" width="95%"/>

---

### 2. Görüntü İşleme Katmanı: OpenCV 3×3 HTP Izgarası & YOLOv11 Tespitleri
Sol sütunda OpenCV ile çizilen 3×3 psikolojik bölge ızgarası, sağ sütunda ise `best.pt` modelinin sınırlayıcı kutu ve güven skoru çıktıları yan yana sunulur.

<img src="docs/screenshots/02_goruntu_isleme_htp_izgara_yolo.png" alt="OpenCV 3x3 HTP Analiz Izgarası ve YOLOv11 Nesne Tespitleri" width="95%"/>

---

### 3. YOLOv11 (`best.pt`) Yakın Plan Nesne Tespiti
Modelin örnek çizim üzerinde tespit ettiği 8 nesne (`cicek 0.91`, `cicek 0.90`, `ev 0.89`, `gunes 0.87`, `agac 0.87`, `aile 0.82`, `bulut 0.69`, `bulut 0.57`):

<img src="docs/screenshots/03_yolo_tespit_detayi.png" alt="YOLOv11 best.pt Yakın Plan Nesne Tespiti" width="76%"/>

---

### 4. Konumsal & Oransal Özellik Çıkarımı (`Teknik Veri & HTP Prompt`)
`get_location_label()` ve `get_size_label()` fonksiyonları her nesnenin merkez koordinatını ve alan yüzdesini hesaplayarak dil modellerine aktarılacak şeffaf teknik veriyi üretir.

<img src="docs/screenshots/04_teknik_veri_prompt_cikarma.png" alt="Teknik Veri ve HTP Özellik Çıkarımı" width="95%"/>

---

### 5. Çoklu Yapay Zekâ (Google Gemini 2.0 & DeepSeek-V3) Paralel Analiz Raporu
İki bağımsız LLM'in aynı objektif görüntü işleme verileri üzerinden ürettiği karşılaştırmalı ebeveyn içgörü raporları yan yana görüntülenir.

<img src="docs/screenshots/05_coklu_llm_psikolojik_analiz.png" alt="Google Gemini 2.0 ve DeepSeek-V3 Paralel Analiz Raporu" width="95%"/>

---

## 🏗️ Görüntü İşleme ve Yapay Zekâ Boru Hattı

```mermaid
flowchart LR
    IMG["🖼️ Çocuk Çizimi<br/>(JPG / PNG / JPEG)"] --> CV["📐 OpenCV 3×3 Izgara<br/>(draw_grid_on_image)"]
    IMG --> YOLO["👁️ YOLOv11 (best.pt)<br/>13 Özel HTP & Duygu Sınıfı"]
    YOLO --> FEAT["📊 Özellik Çıkarımı<br/>Konum (cx, cy) + Alan Oranı (%)"]
    FEAT --> PROMPT["📝 HTP Kurallı Prompt<br/>(Sol/Merkez/Sağ · Küçük/Büyük)"]
    PROMPT --> GEMINI["🔵 Google Gemini 2.0 Flash"]
    PROMPT --> DEEPSEEK["🐳 DeepSeek-V3"]
    CV & YOLO & GEMINI & DEEPSEEK --> UI["🎨 Streamlit Web Arayüzü<br/>Görsel + Çift LLM Raporu"]
```

---

## 🧩 13 Özel Eğitilmiş YOLO Sınıfı ve HTP Kuralları

### Eğitilmiş `best.pt` Model Sınıfları
| Kategori | Sınıflar (`model.names`) |
| :--- | :--- |
| **HTP Ana Figürleri** | `ev`, `agac`, `aile` |
| **Duygu Yüz İfadeleri** | `gulen_yuz`, `uzgun_yuz`, `kizgin_yuz`, `korkmus_yuz` |
| **Doğa & Çevre Sembolleri** | `gunes`, `bulut`, `ay`, `yildiz`, `cicek`, `araba` |

### Konum & Ölçek Matematiksel Kuralları (`app.py`)
| Analiz Boyutu | Hesaplama Kuralı | HTP Psikolojik Etiketi |
| :--- | :--- | :--- |
| **Yatay Konum (`cx`)** | `< W/3` · `W/3 – 2W/3` · `> 2W/3` | `Sol (Geçmiş/Anne)` · `Merkez (Benlik)` · `Sağ (Gelecek/Baba)` |
| **Dikey Konum (`cy`)** | `< H/3` · `H/3 – 2H/3` · `> 2H/3` | `Üst (Hayal)` · *(Orta)* · `Alt (Gerçeklik)` |
| **Alan Oranı (`ratio`)** | `< %5` · `%5–%15` · `%15–%40` · `> %40` | `Çok Küçük (Çekingen)` · `Küçük` · `Orta (Dengeli)` · `Büyük (Baskın)` |

---

## 🚀 Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Bağımlılıkları Yükleyin
```bash
git clone https://github.com/hndnacar/cocuk_resimlerinden_psikanaliz.git
cd cocuk_resimlerinden_psikanaliz

python -m venv .venv
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. API Anahtarlarını Güvenli Şekilde Tanımlayın
```bash
cp .env.example .env
```
`.env` dosyasını açıp kendi anahtarlarınızı girin:
```env
GOOGLE_API_KEY=your_google_gemini_api_key
DEEPSEEK_API_KEY=your_deepseek_api_key
```

> 🔒 **Güvenlik:** `.env` dosyası `.gitignore` içindedir ve kesinlikle sürüm kontrolüne dahil edilmez. Kaynak kodda sabit (hardcoded) API anahtarı bulunmaz.

### 3. Streamlit Uygulamasını Başlatın
```bash
streamlit run app.py
```

---

## 📂 Proje Dosya Yapısı

```text
cocuk_resimlerinden_psikanaliz/
├── app.py                                              # Streamlit arayüzü, OpenCV 3×3 ızgara, YOLOv11 & çift LLM akışı
├── best.pt                                             # 13 HTP & duygu sınıfıyla özel eğitilmiş YOLOv11 ağırlık dosyası
├── requirements.txt                                    # Python bağımlılıkları
├── .env.example                                        # API anahtarı ortam değişkeni şablonu
├── .gitignore                                          # .env ve geçici dosyaları hariç tutar
├── docs/
│   └── screenshots/
│       ├── 01_ana_ekran_yukleme.png                    # Ana ekran ve çizim yükleme
│       ├── 02_goruntu_isleme_htp_izgara_yolo.png       # OpenCV 3×3 ızgara + YOLOv11 tespitleri
│       ├── 03_yolo_tespit_detayi.png                   # Yakın plan YOLOv11 bounding box çıktısı
│       ├── 04_teknik_veri_prompt_cikarma.png           # HTP konum/alan tablosu ve LLM prompt verisi
│       └── 05_coklu_llm_psikolojik_analiz.png          # Gemini 2.0 & DeepSeek-V3 paralel analiz kartları
└── README.md
```

---

## ⚠️ Etik ve Klinik Sorumluluk Reddi

**Pedagog AI Vision**, bilgisayarlı görü ve üretken yapay zekâ tekniklerinin çocuk çizimleri üzerinde veri odaklı ön değerlendirme desteğini gösteren bir araştırma ve mühendislik prototipidir. Üretilen çıktı ve yorumlar **tıbbi veya klinik psikolojik tanı niteliği taşımaz**; uzman çocuk psikoloğu / pedagog değerlendirmesinin yerine geçmez.

---

## 👤 Geliştirici

**Handan Acar** — Bilgisayar Mühendisi  
[Portföy](https://hndnacar.github.io) • [GitHub](https://github.com/hndnacar) • [LinkedIn](https://linkedin.com/in/handanacr)
