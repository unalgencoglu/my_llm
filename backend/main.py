from flask import Flask, request, jsonify
import ollama

app = Flask(__name__)
MODEL = "qwen3.5:9b"
mesajlar = [{"role": "system", "content": "Sen ders çalışma planı yapabilen ve takvim üzerinden planlama yapabilen bir Türkçe asistansın."}]


@app.route("/")
def anasayfa():
    return jsonify({"durum": "Calisiyor"})

@app.route("/chat", methods=["POST"])
def chat():
    veri = request.get_json(silent=True)
    if not isinstance(veri, dict):
        return jsonify({"hata": "JSON nesnesi gönderilmeli"}), 400
    
    mesaj = veri.get("mesaj")
    if not mesaj:
        return jsonify({"hata": "mesaj gerekli"}), 400
    
    mesajlar.append({"role": "user", "content": mesaj})
    sonuc = ollama.chat(model=MODEL, messages=mesajlar)
    cevap = sonuc["message"]["content"]
    mesajlar.append({"role": "assistant", "content": cevap})
    
    return jsonify({"cevap": cevap})
        
if __name__ == "__main__":
    app.run(debug=True)