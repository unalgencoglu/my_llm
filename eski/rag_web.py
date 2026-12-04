import io
import numpy as np
import ollama
import streamlit as st
from pypdf import PdfReader

EMBED_MODEL = "bge-m3"
CHAT_MODEL = "qwen3.5:9b"

st.title("📄 Notlarımla Sohbet")


def parcala(metin, boyut=800, ortusme=100):
    parcalar = []
    for i in range(0, len(metin), boyut - ortusme):
        parca = metin[i:i + boyut].strip()
        if parca:
            parcalar.append(parca)
    return parcalar


@st.cache_data(show_spinner="PDF işleniyor...")
def pdf_hazirla(pdf_bayt):
    reader = PdfReader(io.BytesIO(pdf_bayt))
    if reader.is_encrypted:
        reader.decrypt("")
    metin = "\n".join(s.extract_text() or "" for s in reader.pages)
    parcalar = parcala(metin)
    if not parcalar:
        return [], None
    vektorler = np.array(ollama.embed(model=EMBED_MODEL, input=parcalar)["embeddings"])
    return parcalar, vektorler


def ara(soru, parcalar, vektorler, k=3):
    soru_v = np.array(ollama.embed(model=EMBED_MODEL, input=[soru])["embeddings"][0])
    benzerlik = vektorler @ soru_v / (np.linalg.norm(vektorler, axis=1) * np.linalg.norm(soru_v))
    en_iyi = np.argsort(benzerlik)[::-1][:k]
    return [(parcalar[i], benzerlik[i]) for i in en_iyi]


# 1) PDF yükleme
dosya = st.sidebar.file_uploader("PDF yükle", type="pdf")
if not dosya:
    st.info("Başlamak için soldan bir PDF yükle.")
    st.stop()

parcalar, vektorler = pdf_hazirla(dosya.getvalue())
if not parcalar:
    st.error("PDF'ten metin çıkarılamadı. Taranmış (resim) bir PDF olabilir.")
    st.stop()
st.sidebar.success(f"{len(parcalar)} parça hazır")

# 2) Sohbet geçmişi
if "rag_mesajlar" not in st.session_state:
    st.session_state.rag_mesajlar = []

for m in st.session_state.rag_mesajlar:
    with st.chat_message(m["role"]):
        st.write(m["content"])

# 3) Soru
if soru := st.chat_input("Notların hakkında bir soru sor..."):
    st.session_state.rag_mesajlar.append({"role": "user", "content": soru})
    with st.chat_message("user"):
        st.write(soru)

    bulunanlar = ara(soru, parcalar, vektorler)
    baglam = "\n\n---\n\n".join(p for p, _ in bulunanlar)

    prompt = f"""Kaynak:
{baglam}

Soru: {soru}"""

    sistem = {
        "role": "system",
        "content": "Sen öğrencinin notlarına dayanarak Türkçe cevap veren bir asistansın. "
                   "Sadece verilen kaynağı kullan. Cevap kaynakta yoksa 'Notlarda bu bilgi yok.' de, uydurma.",
    }
    gonderilecek = [sistem] + st.session_state.rag_mesajlar[:-1] + [{"role": "user", "content": prompt}]

    def akis():
        for parca in ollama.chat(model=CHAT_MODEL, messages=gonderilecek, stream=True):
            yield parca["message"]["content"]

    with st.chat_message("assistant"):
        cevap = st.write_stream(akis())
        with st.expander("Kullanılan kaynak parçalar"):
            for p, puan in bulunanlar:
                st.caption(f"Benzerlik: {puan:.2f}")
                st.text(p)

    st.session_state.rag_mesajlar.append({"role": "assistant", "content": cevap})