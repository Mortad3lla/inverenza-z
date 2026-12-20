# Third-party notices / Avvisi di terze parti

Il codice di inverenza-z è distribuito con la licenza MIT (vedi `LICENSE`).
Alcune parti sono derivate da progetti di altri autori o ne seguono il funzionamento: qui sotto sono elencati
con le loro licenze. inverenza-z non contiene librerie esterne né file di modelli.

---

## llama.cpp / ggml

- Progetto: https://github.com/ggml-org/llama.cpp
- Licenza: MIT
- Cosa è derivato: i motori di inferenza seguono il codice di llama.cpp per
  - il formato dei file GGUF e i metadati del tokenizer;
  - i grafi di calcolo delle architetture `qwen3`, `qwen35` e `qwen4exp` (Gated DeltaNet, MoE, hyper-connection,
    tabella n-grammi, attenzione sparsa QSA);
  - la decodifica dei formati quantizzati (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K).

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Qwen (Alibaba Cloud)

- Progetto: https://huggingface.co/Qwen (es. https://huggingface.co/Qwen/Qwen3-4B)
- Licenza: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- Cosa è derivato: in `server/Strumenti.cs` il testo con cui si spiegano al modello gli strumenti
  (formato `<tools>`, `<tool_call>`, `<function=...>`) e il formato della chat (`<|im_start|>`, `<think>`)
  seguono i chat template dei modelli Qwen.
- I modelli Qwen non sono inclusi in questo repository: ognuno ha la propria licenza, indicata nella sua pagina.

---

## Idee riprese (nessun codice copiato)

- **DFloat11** e **ZipNN**: l'idea di comprimere senza perdita i pesi BF16 codificando a parte gli esponenti
  (in inverenza-z: Huffman per tensore, formato `.ggufz`).
- **tiktoken**: la regola per unire i token quando il file non contiene i "merges" (vince la fusione con il token più basso).
