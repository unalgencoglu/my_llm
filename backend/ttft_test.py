import ollama, json, time

MODEL = "qwen3.5:9b"
mesajlar = [{"role": "user", "content": "Yapay zeka nedir? 3 cümleyle anlat."}]

ttft = None
baslangic = time.perf_counter()

for parca in ollama.chat(model=MODEL, messages=mesajlar, stream=True, think=False, options={"temperature": 0}):
    if ttft is None:
        ttft = time.perf_counter() - baslangic
    print(parca["message"]["content"], end="", flush=True)
    son_parca = parca
    
print()
print(f"TTFT: {ttft * 1000:.0f} ms")
print(f"Çıkış token: {son_parca["eval_count"]}")

cikis_token = son_parca["eval_count"]
uretim_sn = son_parca["eval_duration"] / 1e9
token_s = cikis_token / uretim_sn

kayit = {
    "donanim": "RTX 4060",
    "model": MODEL,
    "ttft_ms": round(ttft * 1000),
    "cikis_token": cikis_token,
    "token_s": round(token_s),
}

with open("backend/results/results.json", "w", encoding="utf-8") as f:
    json.dump(kayit, f, ensure_ascii=False, indent=2)