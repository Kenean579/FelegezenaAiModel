import streamlit as st
import tensorflow as tf
import numpy as np
import json
import pickle
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- APP CONFIG ---
st.set_page_config(
    page_title="Felegezena AI", 
    page_icon="📱", 
    layout="wide", 
    initial_sidebar_state="expanded"
)

# --- ULTRA-VISIBLE STYLING ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;700;800&family=Noto+Sans+Ethiopic:wght@400;700;900&display=swap');
    
    /* 1. GLOBAL THEME */
    .stApp {
        background-color: #1e1b4b; 
        color: #FFFFFF !important;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* 2. SUPER-VISIBLE SIDEBAR NAVIGATION */
    [data-testid="stSidebar"] {
        background-color: #020617 !important; /* Even darker for better contrast */
        border-right: 6px solid #fbbf24;
        width: 400px !important; /* Increased sidebar width for larger buttons */
    }
    
    /* Header in Sidebar */
    .sidebar-title {
        color: #fbbf24 !important;
        font-family: 'Noto Sans Ethiopic', sans-serif;
        font-size: 40px !important;
        font-weight: 900;
        text-align: center;
        margin-bottom: 20px;
        text-shadow: 0px 0px 15px rgba(251, 191, 36, 0.5);
    }

    /* THE MEGA BUTTONS */
    .stButton > button {
        width: 100% !important;
        background-color: rgba(255, 255, 255, 0.05) !important;
        border: 3px solid #fbbf24 !important; /* Thicker Gold Border */
        color: #FFFFFF !important;
        
        /* THE CRITICAL VISIBILITY UPDATES */
        font-size: 30px !important; 
        font-weight: 900 !important;
        padding: 25px 20px !important; /* Much taller buttons */
        margin-bottom: 15px !important;
        
        font-family: 'Noto Sans Ethiopic', sans-serif !important;
        border-radius: 15px !important;
        transition: all 0.3s ease !important;
        text-align: center !important;
        letter-spacing: 1px;
    }

    .stButton > button:hover {
        background-color: #fbbf24 !important;
        color: #000000 !important;
        transform: scale(1.05); /* Slight grow on hover */
        box-shadow: 0px 0px 30px rgba(251, 191, 36, 0.8);
    }

    /* 3. MAIN TITLE AT TOP */
    .app-title {
        text-align: center;
        font-family: 'Noto Sans Ethiopic', sans-serif;
        font-size: 60px !important;
        font-weight: 900;
        color: #FFFFFF;
        margin-top: -20px;
        margin-bottom: 40px;
        text-shadow: 2px 2px 10px rgba(0,0,0,0.5);
    }

    /* 4. NEWS CARDS */
    .news-card {
        background: #312e81; 
        border-radius: 20px;
        padding: 35px;
        margin-bottom: 25px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-left: 10px solid #fbbf24; /* Even thicker gold strip */
        box-shadow: 0 15px 35px rgba(0,0,0,0.4);
    }

    .news-category {
        color: #fbbf24;
        font-size: 16px;
        font-weight: 900;
        text-transform: uppercase;
        margin-bottom: 15px;
        letter-spacing: 2px;
    }

    .news-text {
        font-family: 'Noto Sans Ethiopic', sans-serif;
        font-size: 24px; /* Larger body text for far-viewing */
        line-height: 1.6;
        color: #ffffff;
    }

    .news-footer {
        display: flex;
        justify-content: flex-end;
        font-size: 14px;
        color: #fbbf24;
        margin-top: 20px;
        font-weight: 900;
        opacity: 0.8;
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width: 12px; }
    ::-webkit-scrollbar-thumb { background: #fbbf24; border-radius: 10px; }
    </style>
    """, unsafe_allow_html=True)

# --- CORE LOGIC (UNTOUCHED) ---
@st.cache_resource
def load_all():
    model = tf.keras.models.load_model('amharic_news_model.keras')
    with open('tokenizer.json', 'r', encoding='utf-8') as f: tok = json.load(f)
    with open('label_encoder.pkl', 'rb') as f: enc = pickle.load(f)
    with open('model_config.json', 'r', encoding='utf-8') as f: cfg = json.load(f)
    return model, tok, enc, cfg

def predict_safe(text, model, tok, enc, cfg):
    max_vocab = 20000 
    word_idx = tok['word_index']
    oov_id = word_idx.get(tok['oov_token'], 1)
    clean = re.sub(r'[^\w\s]', '', text).strip()
    seq = [word_idx.get(w, oov_id) for w in clean.split()]
    seq = [wid if wid < max_vocab else oov_id for wid in seq]
    pad = pad_sequences([seq], maxlen=cfg['max_length'], padding='post', truncating='post')
    pred = model.predict(pad, verbose=0)[0]
    idx = np.argmax(pred)
    return enc.inverse_transform([idx])[0], pred[idx]

# --- APP START ---
def main():
    model, tok, enc, cfg = load_all()
    
    if 'category' not in st.session_state:
        st.session_state.category = "All"

    # --- SIDEBAR: MEGA-VISIBLE NAVIGATION ---
    with st.sidebar:
        st.markdown("<div class='sidebar-title'>☰ ማውጫ</div>", unsafe_allow_html=True)
        
        menu = {
            "All": "🏠 መነሻ",
            "ሀገር አቀፍ ዜና": "🏛️ ሀገር አቀፍ",
            "ስፖርት": "⚽ ስፖርት",
            "ፖለቲካ": "⚖️ ፖለቲካ",
            "ቢዝነስ": "💰 ቢዝነስ",
            "ዓለም አቀፍ ዜና": "🌍 ዓለም አቀፍ",
            "መዝናኛ": "🎬 መዝናኛ"
        }

        for internal, display in menu.items():
            # Highlight the button if it's the active category
            is_active = st.session_state.category == internal
            if st.button(display, key=f"nav_{internal}"):
                st.session_state.category = internal
        
        st.sidebar.markdown("<br><br>", unsafe_allow_html=True)
        st.sidebar.caption("High-Visibility Edition v5.0")

    # --- MAIN CONTENT ---
    st.markdown("<h1 class='app-title'>ፈለገ-ዜና</h1>", unsafe_allow_html=True)
    
    # Active Category Banner
    st.markdown(f"<div style='background:#fbbf24; padding:15px; border-radius:15px; text-align:center; color:#000000; font-size:24px; font-weight:900; margin-bottom:40px; box-shadow: 0px 10px 20px rgba(0,0,0,0.3);'>አሁን በማየት ላይ ያሉት: {st.session_state.category.upper()}</div>", unsafe_allow_html=True)

    # Data Display
    with open('sample_articles.json', 'r', encoding='utf-8') as f:
        samples = json.load(f)

    count = 0
    with st.spinner("Analyzing Feed..."):
        for art in samples:
            label, score = predict_safe(art['text'], model, tok, enc, cfg)
            
            if st.session_state.category != "All" and label != st.session_state.category:
                continue
            
            count += 1
            st.markdown(f"""
                <div class="news-card">
                    <div class="news-category">{label}</div>
                    <div class="news-text">{art['text']}</div>
                    <div class="news-footer">
                        AI CONFIDENCE: {score*100:.1f}% • VERIFIED
                    </div>
                </div>
            """, unsafe_allow_html=True)

    if count == 0:
        st.info("ምንም ዜና አልተገኘም::")

if __name__ == "__main__":
    main()