import ollama
import streamlit as st

MODEL = st.sidebar.selectbox("Model", ["qwen3.5:9b", "gemma3:4b", "qwen3.8:27b"])

st.title("Yerel Asistan")
st.caption(f"Model: {MODEL} · Bilgisayarında çalışıyor")

if "mesajlar" not in st.session_state:
    st.session_state.mesajlar = [
        {"role": "system", "content": "Sen yardımsever bir Türkçe asistansın."}
    ]

for m in st.session_state.mesajlar:
    if m["role"] != "system":
        with st.chat_message(m["role"]):
            st.write(m["content"])
            
if girdi := st.chat_input(
    "Bir şey yaz veya resim ekle...",
    accept_file=True,
    file_type=["png", "jpg", "jpeg"],
):
    
    soru = girdi.text or "Bu resimde ne var? Detaylı anlat."
    resimler = [f.getvalue() for f in girdi.files]
    
    mesaj = {"role": "user", "content": soru}
    if resimler:
        mesaj["images"] = resimler
    st.session_state.mesajlar.append(mesaj)
    
    with st.chat_message("user"):
        for resim in resimler:
            st.image(resim, width=300)
        st.write(soru)
        
def akis():
    for part in ollama.chat(model=MODEL, messages=st.session_state.mesajlar, stream=True):
        yield part["message"]["content"]
        
with st.chat_message("assistant"):
    answer = st.write_stream(akis())
    
st.session_state.mesajlar.append({"role": "assistant", "content": answer})