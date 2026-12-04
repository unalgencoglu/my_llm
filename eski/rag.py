import numpy as np
import ollama
from pypdf import PdfReader

PDF = "WP_01.pdf"
EMBED_MODEL  = "bge-m3"
CHAT_MODEL = "qwen3.5:9b"

reader = PdfReader(PDF)
metin = "\n".join(sayfa.extract_text() or "" for sayfa in reader.pages)
print(f"{len(reader.pages)} sayfa, {len(metin)} karakter okundu")

def parcala(metin, boyut=800, ortusme=100):
    parcalar = []
    for i in range(0, len(metin), boyut - ortusme):
        parca = metin[i:i + boyut].strip()
        if parca:
            parcalar.append(parca)
    return parcalar

parcalar = parcala(metin)
print(f"{len(parcalar)} parça oluşturuldu")

vektorler = np.array(ollama.embed(model=EMBED_MODEL, input=parcalar)["embeddings"])
print("Vektör boyutu: ", vektorler.shape)

while True:
    soru = input("\nSoru: ")
    if soru.lower() in ("çık", "exit"):
        break
    
    soru_v = np.array(ollama.embed(model=EMBED_MODEL, input=[soru])["embeddings"][0])
    
    benzerlik = vektorler @ soru_v / (np.linalg.norm(vektorler, axis=1) * np.linalg.norm(soru_v))
    en_iyi = np.argsort(benzerlik)[::-1][:3]
    
    for i in en_iyi:
        print(f" [parça {i} , benzerlik {benzerlik[i]:.2f}] {parcalar[i][:80]}...")
        
    baglam = "\n\n---\n\n".join(parcalar[i] for i in en_iyi)
    
    prompt = f"""Aşağıdaki kaynak metne dayanarak soruyu Türkçe cevapla.
    Cevap kaynakta yoksa "Notlarda bu bilgi yok." de, uydurma.
    
    Kaynak:
    {baglam}
    
    Soru: {soru}"""
    
    print("\nCevap: ", end="")
    for parca in ollama.chat(model=CHAT_MODEL, messages=[{"role": "user", "content": prompt}], stream=True):
        print(parca["message"]["content"], end="", flush=True)
    print()