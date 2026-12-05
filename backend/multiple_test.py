import ollama, json, time

MODEL = "qwen3.5:9b"
TEKRAR = 3
sorular = [
    "Yapay zeka nedir? 3 cümleyle anlat",
    "Python ile Java arasındaki farkları açıkla",
    "Türkiye'nin başkenti neresidir?",
]

ollama.chat(model=MODEL, messages=[{"role": "user", "content": "merhaba"}], think=False)

sonuclar = []

for soru_no, soru in enumerate(sorular):
    for tekrar in range(TEKRAR):
        mesajlar = [{"role": "user", "content": soru}]
        
        ttft = None
        baslangic = time.perf_counter()

        for parca in ollama.chat(model=MODEL, messages=mesajlar, stream=True, think=False, options={"temperature": 0}):
            if ttft is None:
                ttft = time.perf_counter() - baslangic
            print(parca["message"]["content"], end="", flush=True)
            son_parca = parca
            
        cikis_token = son_parca["eval_count"]
        uretim_sn = son_parca["eval_duration"] / 1e9
        token_s = cikis_token / uretim_sn
        
        kayit = {
            "donanim": "RTX 4060",
            "model": MODEL,
            "soru_no": soru_no,
            "tekrar": tekrar,
            "ttft_ms": round(ttft * 1000),
            "cikis_token": cikis_token,
            "token_s": round(token_s),
        }
        sonuclar.append(kayit)
        print(f"Soru {soru_no}, tekrar {tekrar}: {kayit["token_s"]} token/s")
with open("backend/results/results.json", "w", encoding="utf-8") as f:
    json.dump(sonuclar, f, ensure_ascii=False, indent=2)