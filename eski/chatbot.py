import ollama

MODEL = "qwen3.5:9b"
messages = [{"role": "system", "content": "Sen yardımsever bir Türkçe asistansın."}] # modelin kuralları belirleniyor

while True:
    question = input("\nSen: ")
    if question.lower() in ("çık", "exit"):
        break
    
    messages.append({"role": "user", "content": question}) # sorular hafızaya ekleniyor
    
    print("Asistan: ", end="", flush=True)
    answer = ""
    for part in ollama.chat(model=MODEL, messages=messages, stream=True):
        text = part["message"]["content"]
        print(text, end="", flush=True)
        answer += text
        
    messages.append({"role": "asistant", "content": answer}) # cevaplar hafızaya ekleniyor