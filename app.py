import streamlit as st
import cv2
import numpy as np
from PIL import Image

# --- IMPORT FILE  ---
import closing
import opening
import erosi
import dilasi

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="IMAGE MORPHOLOGY",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CSS CUSTOM ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
    .main-header {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-header {
        text-align: center; color: #666; margin-bottom: 30px;
    }
    div.stButton > button {
        width: 100%; border-radius: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# BAGIAN SIDEBAR (KONTROL)
# ==========================================
with st.sidebar:
    st.title("Control Center")
    st.caption("Panel Pengaturan Citra")
    
    st.divider()
    
    # 1. INPUT
    st.subheader(" Input Citra")
    uploaded_file = st.file_uploader("Upload Gambar", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
    
    st.divider()

    # 2. THRESHOLD 
    st.subheader(" Threshold (Biner)")
    thresh_val = st.slider("Nilai Ambang Batas", 0, 255, 70) 
    st.caption("Mengubah gambar jadi Hitam-Putih tegas.")
    
    st.divider()

    # 3. PENGATURAN KERNEL 
    st.subheader(" Ukuran Kernel")
    morph_size = st.slider("Besar Kernel (Pixel)", 1, 30, 5, 1)
    st.info(f"Ukuran Matriks: {morph_size} x {morph_size}")
    
    st.divider()

    # 4. PILIH METODE
    st.subheader(" Pilih Algoritma")
    method_option = st.radio(
        "Metode:",
        ('Dilasi', 'Erosi', 'Opening', 'Closing'),
        label_visibility="collapsed"
    )

    # 5. ITERASI 
    nilai_iterasi = 1 
    if method_option in ["Dilasi", "Erosi"]:
        st.write("") 
        st.markdown("**Pengaturan Iterasi**")
        nilai_iterasi = st.slider(
            "Jumlah Pengulangan", 
            min_value=1, max_value=10, value=1
        )
        st.caption(f"Looping: {nilai_iterasi} kali")


# ==========================================
# BAGIAN MAIN AREA (OUTPUT)
# ==========================================
st.markdown("<h1 class='main-header'>IMAGE PRE-PROCESSING TOOL</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Dilation, Erosion, Opening, & Closing Operations</p>", unsafe_allow_html=True)

if uploaded_file is not None:
    # --- PRE-PROCESSING ---
    image_pil = Image.open(uploaded_file)
    img_array = np.array(image_pil.convert('RGB')) # Ini gambar berwarna asli
    
    # 1. Grayscale
    gray_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    
    # 2. Thresholding (Biner)
    _, binary_image = cv2.threshold(gray_image, thresh_val, 255, cv2.THRESH_BINARY)

    # ---FITUR LIHAT GAMBAR ASLI ---
    with st.expander(" Klik disini untuk melihat Gambar Asli (Berwarna)"):
        st.image(image_pil, caption="Gambar Original Upload User", use_container_width=True)

    # --- LAYOUT VISUALISASI ---
    col1, col2 = st.columns(2, gap="medium")

    # KIRI: INPUT (BINARY)
    with col1:
        st.markdown("###  Input (Threshold)")
        with st.container(border=True):
            # Kita tampilkan binary_image (Hitam Putih) karena ini yang akan diproses
            st.image(binary_image, use_container_width=True, channels="GRAY")
            st.caption(f"Threshold: {thresh_val} ")

    # KANAN: HASIL PROSES
    with col2:
        result_image = None
        desc = ""
        
        # --- LOGIC UTAMA ---
        if method_option == 'Dilasi':
            result_image = dilasi.process(binary_image, iterasi=nilai_iterasi, k_size=morph_size)
            desc = f"Dilasi ({nilai_iterasi}x) - Mempertebal objek putih (menambah piksel)."
            
        elif method_option == 'Erosi':
            result_image = erosi.process(binary_image, iterasi=nilai_iterasi, k_size=morph_size)
            desc = f"Erosi ({nilai_iterasi}x) - Mengikis objek putih (menghilangkan noise kecil)."
            
        elif method_option == 'Opening':
            result_image = opening.process(binary_image, k_size=morph_size)
            desc = "Opening - Menghilangkan noise (bintik putih) di background."
            
        elif method_option == 'Closing':
            result_image = closing.process(binary_image, k_size=morph_size)
            desc = "Closing - Menutup lubang hitam kecil di dalam objek."

        # OUTPUT
        st.markdown(f"###  Hasil: {method_option}")
        with st.container(border=True):
            st.image(result_image, use_container_width=True, channels="GRAY")
            st.success(f"Kernel: {morph_size}x{morph_size} | {desc}")
else:
    st.markdown("<br><br>", unsafe_allow_html=True)
    col_center = st.columns([1, 2, 1])
    with col_center[1]:
        st.info("Silakan upload gambar pada menu di sebelah Kiri.")