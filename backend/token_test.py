import ollama

MODEL = "qwen3.5:9b"
mesajlar = [{"role": "system", "content": "Sen talimatlara uyan ve sadece istenileni yapan bir asistansın"}]

soru = "Yapay zeka nedir? 3 cümleyle anlat."
mesajlar.append({"role": "user", "content": soru})

sonuc = ollama.chat(model=MODEL, messages=mesajlar, think=False, options={"temperature": 0})

print("-> ", sonuc["message"]["content"])

giris_token = sonuc["prompt_eval_count"]
cikis_token = sonuc["eval_count"]
yukleme_sn = sonuc["load_duration"] / 1e9
uretim_sn = sonuc["eval_duration"] / 1e9
token_s = cikis_token / uretim_sn

print(f"Giriş token: {giris_token}")
print(f"Çıkış token: {cikis_token}")
print(f"Yükleme süresi: {yukleme_sn}")
print(f"Hız: {token_s:.1f} token/s")