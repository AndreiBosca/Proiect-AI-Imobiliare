import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import time 

#
st.set_page_config(
    page_title="Imobiliare AI Pro",
    page_icon="🏢",
    layout="wide" 
)


st.markdown("""
    <style>
    /* 1. Modificam fundalul Meniului Lateral (Sidebar) */
    section[data-testid="stSidebar"] {
        background-color: #0e1117; /* Albastru foarte inchis (Dark Mode) */
        background-image: linear-gradient(#1A253A, #0e1117); /* Gradient subtil */
    }
    
    /* 2. Fortam textul din meniu sa fie ALB pentru contrast */
    section[data-testid="stSidebar"] h1, 
    section[data-testid="stSidebar"] h2, 
    section[data-testid="stSidebar"] h3, 
    section[data-testid="stSidebar"] label, 
    section[data-testid="stSidebar"] .stRadio div {
        color: white !important;
    }
    
    /* 3. Fundalul zonei principale */
    .main {
        background-color: #f8f9fa; /* Gri foarte deschis */
    }
    
    /* 4. Stilizare Butoane (Efecte la hover) */
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B; /* Rosu Streamlit */
        color: white;
        border-radius: 10px;
        height: 50px;
        font-weight: bold;
        border: none;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: 0.3s; /* Animatie lina */
    }
    .stButton>button:hover {
        background-color: #ff3333;
        transform: translateY(-2px); /* Butonul se ridica putin */
    }

    /* 5. Carduri personalizate pentru afisarea rezultatelor (Preturi) */
    .stat-box {
        background-color: white;
        padding: 25px;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        text-align: center;
        margin-bottom: 20px;
        transition: 0.3s;
    }
    .stat-box:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 25px rgba(0,0,0,0.1);
    }
    
    h1 { color: #2c3e50; }
    h3 { color: #34495e; }
    </style>
    """, unsafe_allow_html=True)


if 'istoric' not in st.session_state:
    st.session_state['istoric'] = [] 


@st.cache_resource
def incarca_modele():
    try:
        scaler = joblib.load('scaler.pkl')          
        lin_reg = joblib.load('model_liniar.pkl')   
        model_nn = tf.keras.models.load_model('model_nn.keras') 
        return scaler, lin_reg, model_nn
    except:
        return None, None, None

scaler, lin_reg, model_nn = incarca_modele()


if scaler is None:
    st.error("⚠️ EROARE: Nu gasesc modelele. Ruleaza intai 'antrenare_model.py'!")
    st.stop()


with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2040/2040504.png", width=80)
    
    st.markdown("## 🔹 Meniu Principal")
    
    
    pagina = st.radio(
        "Alege o pagină:", 
        ["🏠 Acasă", "🔮 Calculator Preț", "📜 Istoric"]
    )
    
    st.markdown("---")
    st.markdown("<div style='color: #bdc3c7; font-size: 12px;'>Proiect Inteligență Artificială<br>© 2025 Student</div>", unsafe_allow_html=True)


if pagina == "🏠 Acasă":
    st.title("🏡 Imobiliare AI Suite")
    st.markdown("### Platformă avansată de evaluare imobiliară")
    
    st.write("") 
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.info("👋 Bun venit! Această aplicație demonstrează puterea Rețelelor Neuronale în economie.")
        st.markdown("""
        **Cum funcționează?**
        1. Mergi la pagina **Calculator Preț**.
        2. Introduci datele locuinței (mp, an, garaj etc.).
        3. Algoritmul nostru compară datele cu mii de alte case vândute.
        4. Primești un preț estimat instantaneu.
        """)
    
    with col2:
        
        st.markdown("""
        <div class="stat-box">
            <h3 style="margin:0">Precizie AI</h3>
            <h1 style="color: #2ecc71; margin:0">85%</h1>
            <p style="color: grey">Rata de acuratețe</p>
        </div>
        <div class="stat-box">
            <h3 style="margin:0">Date Procesate</h3>
            <h1 style="color: #3498db; margin:0">1,460+</h1>
            <p style="color: grey">Proprietăți în baza de date</p>
        </div>
        """, unsafe_allow_html=True)


elif pagina == "🔮 Calculator Preț":
    st.title("🔮 Estimare Preț Locuință")
    st.markdown("Completează formularul de mai jos pentru a genera o ofertă.")
    
    st.markdown("<br>", unsafe_allow_html=True)

    with st.container():
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📐 Detalii Suprafață")
            
            area = st.number_input("Suprafață Locuibilă (mp/sqft)", 500, 5000, 1500)
            bsmt = st.number_input("Suprafață Subsol", 0, 3000, 800)
            full_bath = st.slider("Număr Băi", 1, 4, 2)

        with col2:
            st.markdown("### 🔨 Detalii Construcție")
            quality = st.slider("Calitate Finisaje (1-10)", 1, 10, 6)
            year = st.number_input("Anul Construcției", 1900, 2024, 2015)
            garage = st.selectbox("Locuri Parcare Garaj", [0, 1, 2, 3, 4])

    st.markdown("<br>", unsafe_allow_html=True)
    
    
    if st.button("CALCULEAZĂ ESTIMAREA 🚀"):
        
        
        input_df = pd.DataFrame({
            'OverallQual': [quality], 'GrLivArea': [area], 'GarageCars': [garage],
            'TotalBsmtSF': [bsmt], 'FullBath': [full_bath], 'YearBuilt': [year]
        })
        
        
        with st.spinner('Inteligența Artificială gândește...'):
        
            input_scaled = scaler.transform(input_df)
            
            
            pret_clasic = lin_reg.predict(input_scaled)[0]
            
            
            pret_ai = model_nn.predict(input_scaled)[0][0]
            
            time.sleep(1) 

        
        st.session_state['istoric'].append({
            'Data': pd.Timestamp.now().strftime("%H:%M:%S"),
            'Suprafață': f"{area} mp",
            'An': year,
            'Calitate': f"{quality}/10",
            'Preț AI': f"${pret_ai:,.0f}"
        })

        
        st.markdown("---")
        st.success("✅ Calcul finalizat!")
        
        res1, res2 = st.columns(2)
        
       
        with res1:
            st.markdown(f"""
            <div class="stat-box" style="border-top: 5px solid #bdc3c7;">
                <h3 style="color: #7f8c8d;">Metoda Clasică (Regresie)</h3>
                <h1 style="color: #2c3e50;">${pret_clasic:,.0f}</h1>
                <p>Bazat pe statistici liniare</p>
            </div>
            """, unsafe_allow_html=True)
            
        
        with res2:
            st.markdown(f"""
            <div class="stat-box" style="border-top: 5px solid #27ae60; background-color: #f0fff4;">
                <h3 style="color: #27ae60;">✨ Rețea Neuronală AI</h3>
                <h1 style="color: #219150;">${pret_ai:,.0f}</h1>
                <p>Bazat pe Deep Learning</p>
            </div>
            """, unsafe_allow_html=True)


elif pagina == "📜 Istoric":
    st.title("📜 Istoric Estimări Sesiune")
    
    if not st.session_state['istoric']:
        st.info("Nu există date în istoric. Fă o predicție întâi!")
    else:
        
        df_ist = pd.DataFrame(st.session_state['istoric'])
        st.table(df_ist)
        
        
        if st.button("Șterge tot istoricul"):
            st.session_state['istoric'] = []
            st.rerun() 