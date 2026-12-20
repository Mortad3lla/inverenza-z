# Finto modello "qwen3" piccolissimo (pesi casuali) in due versioni, BF16 e Q8_0, con i logit di riferimento calcolati
# da numpy in modo indipendente dal C#. Uso: python finto3.py <cartella_uscita> <ids separati da virgola>
# Scrive: finto3_bf16.gguf, finto3_q8.gguf, rif_bf16.txt, rif_q8.txt
import sys, struct, os, numpy as np

out_dir, ids = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
rng = np.random.default_rng(3)
D, L, FFN = 64, 4, 96
H, HKV, HD, BASE = 4, 2, 32, 10000.0
EPS = 1e-6

def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}
b2u = bytes_to_unicode()
tokens = [b2u[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]
ttype = [1] * 256 + [3, 3, 3, 4, 4]
V = len(tokens)

def bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u, (u.astype(np.uint32) << 16).view(np.float32)

def q8_0(f):
    """f: (rows, cols) float32 -> (byte Q8_0, valori ricostruiti)"""
    rows, cols = f.shape
    b = f.reshape(rows, cols // 32, 32)
    d = (np.abs(b).max(axis=2) / 127).astype(np.float16)
    df = d.astype(np.float32)[..., None]
    q = np.where(df != 0, np.round(b / np.where(df == 0, 1, df)), 0).clip(-127, 127).astype(np.int8)
    out = bytearray()
    for r in range(rows):
        for k in range(cols // 32): out += d[r, k].tobytes() + q[r, k].tobytes()
    return bytes(out), (q.astype(np.float32) * df).reshape(rows, cols)

M = {}; Vt = {}   # matrici (float32 prima dell'arrotondamento) e vettori F32
def mat(nome, rows, cols, s=0.15): M[nome] = (rng.standard_normal((rows, cols)) * s).astype(np.float32)
def vec(nome, n, s=0.1): Vt[nome] = (np.ones(n) + rng.standard_normal(n) * s).astype(np.float32)

mat("token_embd.weight", V, D, 0.5)
vec("output_norm.weight", D)
mat("output.weight", V, D, 0.2)
for l in range(L):
    p = f"blk.{l}."
    vec(p + "attn_norm.weight", D); vec(p + "ffn_norm.weight", D)
    vec(p + "attn_q_norm.weight", HD); vec(p + "attn_k_norm.weight", HD)
    mat(p + "attn_q.weight", H * HD, D); mat(p + "attn_k.weight", HKV * HD, D); mat(p + "attn_v.weight", HKV * HD, D)
    mat(p + "attn_output.weight", D, H * HD)
    mat(p + "ffn_gate.weight", FFN, D); mat(p + "ffn_up.weight", FFN, D); mat(p + "ffn_down.weight", D, FFN)

def s_str(x): b = x.encode(); return struct.pack('<Q', len(b)) + b
def kv(k, t, v):
    r = s_str(k) + struct.pack('<I', t)
    if t == 4: r += struct.pack('<I', v)
    elif t == 6: r += struct.pack('<f', v)
    elif t == 8: r += s_str(v)
    elif t == 9:
        et, arr = v; r += struct.pack('<IQ', et, len(arr))
        for a in arr: r += s_str(a) if et == 8 else struct.pack('<i', a)
    return r

A = "qwen3"
meta = [kv("general.architecture", 8, A), kv("general.name", 8, "finto3"),
        kv(f"{A}.block_count", 4, L), kv(f"{A}.context_length", 4, 4096), kv(f"{A}.embedding_length", 4, D),
        kv(f"{A}.feed_forward_length", 4, FFN), kv(f"{A}.attention.head_count", 4, H), kv(f"{A}.attention.head_count_kv", 4, HKV),
        kv(f"{A}.attention.key_length", 4, HD), kv(f"{A}.attention.value_length", 4, HD),
        kv(f"{A}.attention.layer_norm_rms_epsilon", 6, EPS), kv(f"{A}.rope.freq_base", 6, BASE),
        kv("tokenizer.ggml.model", 8, "gpt2"), kv("tokenizer.ggml.pre", 8, "qwen2"),
        kv("tokenizer.ggml.tokens", 9, (8, tokens)), kv("tokenizer.ggml.token_type", 9, (5, ttype)),
        kv("tokenizer.ggml.merges", 9, (8, [])), kv("tokenizer.ggml.eos_token_id", 4, 257)]

def crea(nome_file, tipo):
    T = []; W = {}
    for n, f in M.items():
        if tipo == 30: u, r = bf16(f); T.append((n, 30, [f.shape[1], f.shape[0]], u.tobytes()))
        else: b, r = q8_0(f); T.append((n, 8, [f.shape[1], f.shape[0]], b))
        W[n] = r.astype(np.float64)
    for n, f in Vt.items(): T.append((n, 0, [len(f)], f.tobytes())); W[n] = f.astype(np.float64)
    al = 32
    head = b'GGUF' + struct.pack('<IQQ', 3, len(T), len(meta)) + b''.join(meta)
    off = 0; infos = b''; datas = []
    for n, t, dims, data in T:
        infos += s_str(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', t, off)
        pad = (-len(data)) % al; datas.append(data + b'\0' * pad); off += len(data) + pad
    h = head + infos; h += b'\0' * ((-len(h)) % al)
    with open(os.path.join(out_dir, nome_file), 'wb') as fo: fo.write(h); fo.write(b''.join(datas))
    return W

def rms(x, w): return x / np.sqrt(np.mean(x * x) + EPS) * w
def silu(x): return x / (1 + np.exp(-x))
inv = 1.0 / BASE ** (2.0 * np.arange(HD // 2) / HD)
def rope(v, p):
    v = v.copy(); h = HD // 2; a = p * inv; c, s = np.cos(a), np.sin(a)
    x0, x1 = v[:h].copy(), v[h:].copy()
    v[:h] = x0 * c - x1 * s; v[h:] = x0 * s + x1 * c; return v

def f16(x): return x.astype(np.float32).astype(np.float16).astype(np.float64)   # i motori tengono K e V in FP16

def riferimento(W):
    KC = {l: [] for l in range(L)}; VC = {l: [] for l in range(L)}
    for pos, tok in enumerate(ids):
        x = W["token_embd.weight"][tok].copy()
        for l in range(L):
            p = f"blk.{l}."; xb = rms(x, W[p + "attn_norm.weight"])
            q = W[p + "attn_q.weight"] @ xb; k = W[p + "attn_k.weight"] @ xb; v = W[p + "attn_v.weight"] @ xb
            q = [rope(rms(q[h * HD:(h + 1) * HD], W[p + "attn_q_norm.weight"]), pos) for h in range(H)]
            KC[l].append([f16(rope(rms(k[h * HD:(h + 1) * HD], W[p + "attn_k_norm.weight"]), pos)) for h in range(HKV)])
            VC[l].append([f16(v[h * HD:(h + 1) * HD]) for h in range(HKV)])
            att = []
            for h in range(H):
                g = h // (H // HKV)
                sc = np.array([q[h] @ KC[l][t][g] for t in range(pos + 1)]) / np.sqrt(HD)
                w = np.exp(sc - sc.max()); w /= w.sum()
                att.append(sum(w[t] * VC[l][t][g] for t in range(pos + 1)))
            x = x + W[p + "attn_output.weight"] @ np.concatenate(att)
            xb = rms(x, W[p + "ffn_norm.weight"])
            x = x + W[p + "ffn_down.weight"] @ (silu(W[p + "ffn_gate.weight"] @ xb) * (W[p + "ffn_up.weight"] @ xb))
    return W["output.weight"] @ rms(x, W["output_norm.weight"])

for nome, tipo in (("bf16", 30), ("q8", 8)):
    lg = riferimento(crea(f"finto3_{nome}.gguf", tipo))
    np.savetxt(os.path.join(out_dir, f"rif_{nome}.txt"), lg, fmt="%.9g")
    print(nome, "riferimento: argmax", int(np.argmax(lg)), np.round(lg[:4], 4))
