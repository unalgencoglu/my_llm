import time
import ollama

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