import os
import streamlit as st
from ultralytics import YOLO
import google.generativeai as genai
from openai import OpenAI
from PIL import Image
import io
import cv2
import numpy as np

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# --- API ANAHTARLARI (.env / Ortam Değişkenleri) ---
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")

# --- SAYFA AYARLARI ---
st.set_page_config(
    page_title="Pedagog AI Vision",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* Ana tema */
    .main {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
    }
    
    /* Başlık stili */
    .main-header {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
        text-align: center;
        margin-bottom: 2rem;
        backdrop-filter: blur(10px);
    }
    
    .main-header h1 {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
    }
    
    .main-header p {
        color: #64748b;
        font-size: 1.1rem;
        margin-top: 0.5rem;
    }
    
    /* Kart stili */
    .card {
        background: rgba(255, 255, 255, 0.95);
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.08);
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    
    /* Buton stilleri */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 12px;
        font-weight: 600;
        font-size: 1.1rem;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
    }
    
    /* Model kartları */
    .model-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
    }
    
    .model-card h3 {
        margin: 0 0 1rem 0;
        font-size: 1.5rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    
    .model-result {
        background: rgba(255, 255, 255, 0.15);
        padding: 1rem;
        border-radius: 10px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    /* Yükleme animasyonu */
    .stSpinner > div {
        border-color: #667eea !important;
    }
    
    /* Expander stili */
    .streamlit-expanderHeader {
        background: rgba(102, 126, 234, 0.1);
        border-radius: 10px;
        font-weight: 600;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(255,255,255,0.3), transparent);
        margin: 2rem 0;
    }
    
    /* File uploader */
    .stFileUploader {
        background: rgba(255, 255, 255, 0.95);
        padding: 2rem;
        border-radius: 15px;
        border: 2px dashed #667eea;
    }
    
    /* Başarı mesajı */
    .stSuccess {
        background: rgba(16, 185, 129, 0.1);
        border-left: 4px solid #10b981;
        border-radius: 8px;
    }
    
    /* Uyarı mesajı */
    .stWarning {
        background: rgba(245, 158, 11, 0.1);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
    }
    
    /* Hata mesajı */
    .stError {
        background: rgba(239, 68, 68, 0.1);
        border-left: 4px solid #ef4444;
        border-radius: 8px;
    }
    
    /* İmaj container */
    .stImage {
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- MODEL YÜKLEME ---
@st.cache_resource
def load_models():
    try:
        model_yolo = YOLO("best.pt")
    except Exception as e:
        st.error(f"⚠️ Model dosyası (best.pt) bulunamadı! Hata: {e}")
        return None, None, None
    
    model_gemini = None
    if GOOGLE_API_KEY:
        genai.configure(api_key=GOOGLE_API_KEY)
        try:
            model_gemini = genai.GenerativeModel('gemini-2.0-flash')
        except Exception:
            model_gemini = genai.GenerativeModel('gemini-pro')
    
    try:
        if DEEPSEEK_API_KEY.startswith("sk-"):
            client_deepseek = OpenAI(
                api_key=DEEPSEEK_API_KEY,
                base_url="https://api.deepseek.com"
            )
        else:
            client_deepseek = None
    except Exception as e:
        st.error(f"DeepSeek Bağlantı Hatası: {e}")
        return model_yolo, model_gemini, None
    
    return model_yolo, model_gemini, client_deepseek

# --- YARDIMCI FONKSİYONLAR ---
def get_location_label(box, img_w, img_h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    
    if cx < img_w / 3:
        h_loc = "Sol (Geçmiş/Anne)"
    elif cx < 2 * img_w / 3:
        h_loc = "Merkez (Benlik)"
    else:
        h_loc = "Sağ (Gelecek/Baba)"
    
    if cy < img_h / 3:
        v_loc = "Üst (Hayal)"
    elif cy < 2 * img_h / 3:
        v_loc = ""
    else:
        v_loc = "Alt (Gerçeklik)"
    
    return f"{h_loc} {v_loc}".strip()

def get_size_label(box, img_w, img_h):
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    ratio = box_area / (img_w * img_h)
    
    if ratio < 0.05:
        return "Çok Küçük (Çekingen)"
    elif ratio < 0.15:
        return "Küçük"
    elif ratio < 0.40:
        return "Orta (Dengeli)"
    else:
        return "Büyük (Baskın)"

def draw_grid_on_image(image):
    img_cv = np.array(image)
    h, w, _ = img_cv.shape
    color = (102, 126, 234)
    thickness = 3
    
    cv2.line(img_cv, (w//3, 0), (w//3, h), color, thickness)
    cv2.line(img_cv, (2*w//3, 0), (2*w//3, h), color, thickness)
    cv2.line(img_cv, (0, h//3), (w, h//3), color, thickness)
    cv2.line(img_cv, (0, 2*h//3), (w, 2*h//3), color, thickness)
    
    return Image.fromarray(img_cv)

# --- MODELLER ---
yolo, gemini, deepseek_client = load_models()

# --- HEADER ---
st.markdown("""
<div class="main-header">
    <h1>🎨 Pedagog AI Vision</h1>
    <p>YOLOv11 Nesne Tespiti | Google Gemini 2.0 & DeepSeek-V3 Analizi</p>
</div>
""", unsafe_allow_html=True)

# --- DOSYA YÜKLEME ---
uploaded_file = st.file_uploader(
    "🖼️ Analiz Edilecek Resmi Yükleyin",
    type=["jpg", "png", "jpeg"],
    help="Çocuk çizimlerini yükleyerek psikolojik analiz alabilirsiniz"
)

if uploaded_file and yolo:
    image = Image.open(uploaded_file)
    
    # Orijinal resmi göster
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.image(image, caption='📸 Yüklenen Resim', use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Analiz butonu
    if st.button("🚀 ANALİZİ BAŞLAT", type="primary"):
        
        # --- YOLO ANALİZİ ---
        with st.spinner('🔍 YOLO ile nesneler tespit ediliyor...'):
            results = yolo.predict(image)
            grid_img = draw_grid_on_image(image)
            
            res_plotted = results[0].plot()
            res_plotted_rgb = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
        
        # Görsel sonuçlar
        st.markdown("---")
        st.subheader("📊 Görsel Analiz Sonuçları")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.image(grid_img, caption='🎯 Analiz Izgarası', use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.image(res_plotted_rgb, caption='🎯 Nesne Tespitleri', use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Veri çıkarma
        img_w, img_h = image.size
        analiz_listesi = []
        
        for box in results[0].boxes:
            coords = box.xyxy[0].tolist()
            ad = yolo.names[int(box.cls[0])]
            konum = get_location_label(coords, img_w, img_h)
            boyut = get_size_label(coords, img_w, img_h)
            analiz_listesi.append(f"- {ad}: {konum} konumunda, {boyut} boyutunda.")
        
        analiz_metni = "\n".join(analiz_listesi)
        
        if analiz_listesi:
            st.success(f"✅ {len(analiz_listesi)} nesne tespit edildi!")
            
            with st.expander("🔧 Teknik Veri (Prompt)"):
                st.code(analiz_metni, language="text")
            
            # Prompt hazırlama
            prompt = f"""
Sen uzman bir çocuk psikoloğusun. HTP testini baz al.

VERİLER: {analiz_metni}

KURALLAR:
1. Sol: Geçmiş/Anne, Sağ: Gelecek/Baba, Merkez: Benlik.
2. Küçük: Güvensiz, Büyük: Baskın.

GÖREV: Ebeveyn için 3 maddelik kısa psikolojik içgörü raporu yaz.
            """
            
            st.markdown("---")
            st.subheader("🤖 Yapay Zeka Analizleri")
            
            col_gemini, col_deepseek = st.columns(2)
            
            # Google Gemini
            with col_gemini:
                st.markdown("""
                <div class="model-card" style="background: linear-gradient(135deg, #4285f4 0%, #34a853 100%);">
                    <h3>🔵 Google Gemini 2.0</h3>
                </div>
                """, unsafe_allow_html=True)
                
                if gemini is None:
                    st.warning("⚠️ Google Gemini API Key (.env -> GOOGLE_API_KEY) girilmedi.")
                else:
                    with st.spinner("Gemini düşünüyor..."):
                        try:
                            res = gemini.generate_content(prompt)
                            st.markdown('<div class="model-result">', unsafe_allow_html=True)
                            st.write(res.text)
                            st.markdown('</div>', unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"❌ Hata: {e}")
            
            # DeepSeek
            with col_deepseek:
                st.markdown("""
                <div class="model-card" style="background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);">
                    <h3>🐳 DeepSeek-V3</h3>
                </div>
                """, unsafe_allow_html=True)
                
                if deepseek_client is None:
                    st.warning("⚠️ DeepSeek API Key girilmedi.")
                else:
                    with st.spinner("DeepSeek düşünüyor..."):
                        try:
                            response = deepseek_client.chat.completions.create(
                                model="deepseek-chat",
                                messages=[
                                    {"role": "system", "content": "Sen yardımsever bir pedagogsun."},
                                    {"role": "user", "content": prompt}
                                ],
                                stream=False
                            )
                            st.markdown('<div class="model-result">', unsafe_allow_html=True)
                            st.write(response.choices[0].message.content)
                            st.markdown('</div>', unsafe_allow_html=True)
                        except Exception as e:
                            st.error(f"❌ DeepSeek Hatası: {e}")
        else:
            st.warning("⚠️ Resimde nesne bulunamadı. Lütfen daha net bir çizim yükleyin.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: rgba(255,255,255,0.7); padding: 2rem;">
    <p>Pedagog AI Vision | Powered by YOLOv11, Gemini & DeepSeek</p>
    <p style="font-size: 0.9rem;">🎨 Çocuk psikolojisi için yapay zeka destekli analiz platformu</p>
</div>
""", unsafe_allow_html=True)