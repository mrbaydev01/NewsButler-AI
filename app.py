import streamlit as st
import joblib
from textblob import TextBlob
import requests
from bs4 import BeautifulSoup
from deep_translator import GoogleTranslator
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

# 1. Modelleri ve Tokenizer'ı Yükle
@st.cache_resource
def modelleri_yukle():
    cat_model = joblib.load('haber_modeli.pkl')
    vec = joblib.load('vectorizer.pkl')
    
    # Özetleme Modeli
    model_name = "sshleifer/distilbart-cnn-12-6"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_sum = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_sum.to(device)
    
    return cat_model, vec, model_sum, tokenizer, device

cat_model, vectorizer, model_sum, tokenizer, device = modelleri_yukle()

# Sayfa Ayarları
st.set_page_config(page_title="Metin Analiz AI", page_icon="🛡️", layout="wide")

# --- YENİ EKLENEN GÖRSEL KISMI ---
# Sayfayı 3'e bölüp görseli tam ortaya (col2) yerleştiriyoruz
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    try:
        # Görselin adı proje klasöründekiyle aynı olmalı
        st.image("profil.jpg", use_container_width=True)
    except Exception:
        st.warning("⚠️ profil.jpg dosyası bulunamadı. Lütfen görseli proje klasörüne ekleyin.")
# --------------------------------

st.title("🛡️ Metin Analiz AI: NewsButler v1.0")

# --- GELİŞMİŞ FONKSİYONLAR ---

def ozetle_ve_cevir(ingilizce_metin):
    try:
        # 1. İngilizce Özet Oluştur
        inputs = tokenizer([ingilizce_metin[:3000]], max_length=1024, return_tensors="pt", truncation=True).to(device)
        summary_ids = model_sum.generate(inputs["input_ids"], num_beams=4, min_length=40, max_length=150)
        en_summary = tokenizer.batch_decode(summary_ids, skip_special_tokens=True)[0]
        
        # 2. İngilizce Özeti Türkçeye Çevir
        tr_summary = GoogleTranslator(source='en', target='tr').translate(en_summary)
        return tr_summary
    except Exception as e:
        return f"Özetleme hatası: {e}"

def kelime_bulutu_olustur(metin):
    # Türkçe ve İngilizce yaygın kelimeleri filtrele
    stop_words = ["ve", "bir", "bu", "da", "de", "için", "ile", "the", "and", "is", "of", "to", "in", "it", "that", "with"]
    wc = WordCloud(width=800, height=400, background_color='white', stopwords=stop_words).generate(metin)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    return fig

def guvenlik_filtresi(metin):
    risk_sozlugu = {
        "Sızıntı/İfşa": ["leak", "ifşa", "sızıntı", "breach"],
        "Siber Tehdit": ["hacker", "exploit", "attack", "saldırı", "vulnerability"],
        "Kişisel Veri": ["kimlik", "identity", "passport", "ssn", "phone"]
    }
    bulunanlar = [k for k, v in risk_sozlugu.items() if any(w in metin.lower() for w in v)]
    return bulunanlar

# --- ANA UYGULAMA ---

url = st.text_input("Analiz edilecek haberin URL'sini girin:")

if url:
    try:
        with st.spinner('AI Butler haberi analiz ediyor, lütfen bekleyin...'):
            # 1. Veri Çekme
            headers = {'User-Agent': 'Mozilla/5.0'}
            res = requests.get(url, headers=headers, timeout=15)
            soup = BeautifulSoup(res.text, 'html.parser')
            
            baslik = soup.find('h1').text if soup.find('h1') else "Başlık Bulunamadı"
            paragraflar = [p.text for p in soup.find_all('p')]
            tam_metin = baslik + " " + " ".join(paragraflar)

            # 2. Çeviri ve Hazırlık
            en_metin = GoogleTranslator(source='auto', target='en').translate(tam_metin[:4500])
            
            # 3. Kategori Tahmini
            tfidf_metin = vectorizer.transform([en_metin])
            kategori_tahmini = cat_model.predict(tfidf_metin)[0]
            
            # 4. Özetleme (Türkçeye Geri Çevrili)
            turkce_ozet = ozetle_ve_cevir(en_metin)
            
            # 5. Duygu ve Güvenlik
            oznellik = TextBlob(en_metin).sentiment.subjectivity
            riskler = guvenlik_filtresi(tam_metin)

            # --- EKRAN ÇIKTILARI ---
            st.divider()
            c1, c2, c3 = st.columns(3)
            c1.metric("📍 Kategori", kategori_tahmini)
            c2.metric("📊 Manipülasyon (Öznellik)", f"%{oznellik*100:.1f}")
            c3.metric("🔒 Güvenlik", "TEMİZ" if not riskler else "RİSKLİ")

            tab1, tab2, tab3, tab4 = st.tabs(["🤖 AI Türkçe Özet", "☁️ Kelime Bulutu", "📉 Detaylı Analiz", "🛡️ Güvenlik"])
            
            with tab1:
                st.subheader("Haberin Türkçe Özeti")
                st.success(turkce_ozet)
            
            with tab2:
                st.subheader("Anahtar Kelime Haritası")
                st.pyplot(kelime_bulutu_olustur(tam_metin))
                
            with tab3:
                st.write(f"**Orijinal Başlık:** {baslik}")
                st.progress(oznellik, text="Yazıdaki yorum ağırlığı")
                st.write(tam_metin[:1500] + "...")
                
            with tab4:
                if riskler:
                    for r in riskler: st.error(f"🚩 Tespit Edilen: {r}")
                else:
                    st.success("Güvenlik taraması başarılı.")

    except Exception as e:
        st.error(f"Bir hata oluştu: {e}")