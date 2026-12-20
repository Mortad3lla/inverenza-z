# Crea un finto modello "qwen35" piccolissimo (pesi casuali, diviso in 2 file GGUF) e calcola i logit di riferimento
# con numpy, in modo indipendente dal C#. Uso: python finto35.py <cartella_uscita> <ids separati da virgola>
import sys, struct, os, numpy as np

out_dir, ids = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
rng = np.random.default_rng(5)

D, L, FFN = 64, 8, 96
H, HKV, HD, NROT, BASE = 4, 2, 32, 16, 10000.0
KCONV, DS, HK, HV = 4, 16, 2, 4           # state size, teste K (group_count), teste V (time_step_rank)
DIN = HV * DS
CONV = DIN + 2 * HK * DS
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

T = {}   # nome -> (tipo, dims, bytes, valori float per il riferimento)
def mat(nome, rows, cols, s=0.15):
    u, f = bf16(rng.standard_normal((rows, cols)) * s)
    T[nome] = (30, [cols, rows], u.tobytes(), f)
def vec(nome, n, val=None, s=0.1):
    f = (np.ones(n) + rng.standard_normal(n) * s if val is None else val).astype(np.float32)
    T[nome] = (0, [n], f.tobytes(), f)

mat("token_embd.weight", V, D, 0.5)
vec("output_norm.weight", D)
mat("output.weight", V, D, 0.2)
for l in range(L):
    p = f"blk.{l}."
    vec(p + "attn_norm.weight", D); vec(p + "post_attention_norm.weight", D)
    mat(p + "ffn_gate.weight", FFN, D); mat(p + "ffn_up.weight", FFN, D); mat(p + "ffn_down.weight", D, FFN)
    if (l + 1) % 4 != 0:
        mat(p + "attn_qkv.weight", CONV, D); mat(p + "attn_gate.weight", DIN, D)
        mat(p + "ssm_beta.weight", HV, D); mat(p + "ssm_alpha.weight", HV, D)
        vec(p + "ssm_dt.bias", HV, rng.standard_normal(HV).astype(np.float32))
        vec(p + "ssm_a", HV, -np.exp(rng.standard_normal(HV) * 0.5).astype(np.float32))
        c = (rng.standard_normal((CONV, KCONV)) * 0.4).astype(np.float32)
        T[p + "ssm_conv1d.weight"] = (0, [KCONV, CONV], c.tobytes(), c)
        vec(p + "ssm_norm.weight", DS)
        mat(p + "ssm_out.weight", D, DIN)
    else:
        mat(p + "attn_qkv.weight", H * HD * 2 + 2 * HKV * HD, D)
        mat(p + "attn_output.weight", D, H * HD)
        vec(p + "attn_q_norm.weight", HD); vec(p + "attn_k_norm.weight", HD)


# ---------------- pesi uniti (come llama.cpp create_merged): qkv+gate e beta+alpha per righe
TW = {}
for n, v in T.items():
    if n.endswith("attn_gate.weight") or n.endswith("ssm_alpha.weight"): continue
    if n.endswith("attn_qkv.weight") and (n.replace("attn_qkv", "attn_gate") in T):
        g = T[n.replace("attn_qkv", "attn_gate")]
        TW[n.replace("attn_qkv", "attn_qkv_gate")] = (30, [D, v[1][1] + g[1][1]], v[2] + g[2], None); continue
    if n.endswith("ssm_beta.weight"):
        a = T[n.replace("ssm_beta", "ssm_alpha")]
        TW[n.replace("ssm_beta", "ssm_beta_alpha")] = (30, [D, v[1][1] + a[1][1]], v[2] + a[2], None); continue
    TW[n] = v

# ---------------- scrittura GGUF divisa in 2 parti
def s_str(x): b = x.encode(); return struct.pack('<Q', len(b)) + b
def kv(k, t, v):
    r = s_str(k) + struct.pack('<I', t)
    if t == 4: r += struct.pack('<I', v)
    elif t == 2: r += struct.pack('<H', v)
    elif t == 5: r += struct.pack('<i', v)
    elif t == 6: r += struct.pack('<f', v)
    elif t == 8: r += s_str(v)
    elif t == 9:
        et, arr = v; r += struct.pack('<IQ', et, len(arr))
        for a in arr: r += s_str(a) if et == 8 else struct.pack('<i', a)
    return r
def scrivi(path, kvs, nomi):
    al = 32
    head = b'GGUF' + struct.pack('<IQQ', 3, len(nomi), len(kvs)) + b''.join(kvs)
    off = 0; infos = b''; datas = []
    for n in nomi:
        t, dims, data, _ = TW[n]
        infos += s_str(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', t, off)
        pad = (-len(data)) % al
        datas.append(data + b'\0' * pad); off += len(data) + pad
    h = head + infos; h += b'\0' * ((-len(h)) % al)
    with open(path, 'wb') as f: f.write(h); f.write(b''.join(datas))

A = "qwen35"
meta = [kv("general.architecture", 8, A), kv("general.name", 8, "finto35"),
        kv(f"{A}.block_count", 4, L), kv(f"{A}.embedding_length", 4, D), kv(f"{A}.feed_forward_length", 4, FFN),
        kv(f"{A}.attention.head_count", 4, H), kv(f"{A}.attention.head_count_kv", 4, HKV),
        kv(f"{A}.attention.key_length", 4, HD), kv(f"{A}.attention.value_length", 4, HD),
        kv(f"{A}.attention.layer_norm_rms_epsilon", 6, EPS), kv(f"{A}.rope.dimension_count", 4, NROT),
        kv(f"{A}.rope.freq_base", 6, BASE), kv(f"{A}.ssm.conv_kernel", 4, KCONV), kv(f"{A}.ssm.state_size", 4, DS),
        kv(f"{A}.ssm.group_count", 4, HK), kv(f"{A}.ssm.time_step_rank", 4, HV), kv(f"{A}.ssm.inner_size", 4, DIN),
        kv(f"{A}.full_attention_interval", 4, 4), kv(f"{A}.context_length", 4, 4096),
        kv("tokenizer.ggml.model", 8, "gpt2"), kv("tokenizer.ggml.pre", 8, "qwen35"),
        kv("tokenizer.ggml.tokens", 9, (8, tokens)), kv("tokenizer.ggml.token_type", 9, (5, ttype)),
        kv("tokenizer.ggml.merges", 9, (8, [])), kv("tokenizer.ggml.eos_token_id", 4, 257)]
nomi = list(TW.keys()); meta_n = len(nomi) // 2
scrivi(os.path.join(out_dir, "finto35-00001-of-00002.gguf"),
       meta + [kv("split.no", 2, 0), kv("split.count", 2, 2), kv("split.tensors.count", 5, len(nomi))], nomi[:meta_n])
scrivi(os.path.join(out_dir, "finto35-00002-of-00002.gguf"),
       [kv("split.no", 2, 1), kv("split.count", 2, 2), kv("split.tensors.count", 5, len(nomi))], nomi[meta_n:])

def f16(x): return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)   # i motori tengono K e V in FP16
# ---------------- riferimento numpy (token per token, in float64)
W = {n: v[3].astype(np.float64) for n, v in T.items()}
def rms(x, w): return x / np.sqrt(np.mean(x * x) + EPS) * w
def silu(x): return x / (1 + np.exp(-x))
def l2(x): return x / np.sqrt(np.sum(x * x) + EPS)
inv = 1.0 / BASE ** (2.0 * np.arange(NROT // 2) / NROT)
def rope(v, p):
    v = v.copy(); h = NROT // 2; a = p * inv; c, s = np.cos(a), np.sin(a)
    x0, x1 = v[:h].copy(), v[h:NROT].copy()
    v[:h] = x0 * c - x1 * s; v[h:NROT] = x0 * s + x1 * c; return v
conv_st = {l: np.zeros((KCONV - 1, CONV)) for l in range(L)}
S = {l: np.zeros((HV, DS, DS)) for l in range(L)}         # S[h][i_k][j_v]
KC = {l: [] for l in range(L)}; VC = {l: [] for l in range(L)}
for pos, tok in enumerate(ids):
    x = W["token_embd.weight"][tok].copy()
    for l in range(L):
        p = f"blk.{l}."; xb = rms(x, W[p + "attn_norm.weight"])
        if (l + 1) % 4 != 0:
            mix = W[p + "attn_qkv.weight"] @ xb; z = W[p + "attn_gate.weight"] @ xb
            be = W[p + "ssm_beta.weight"] @ xb; al = W[p + "ssm_alpha.weight"] @ xb
            win = np.vstack([conv_st[l], mix]); conv_st[l] = win[1:]
            y = silu(np.sum(win.T * W[p + "ssm_conv1d.weight"], axis=1))
            q = y[:HK * DS].reshape(HK, DS); k = y[HK * DS:2 * HK * DS].reshape(HK, DS); v = y[2 * HK * DS:].reshape(HV, DS)
            q = np.array([l2(r) for r in q]); k = np.array([l2(r) for r in k])
            o = np.zeros((HV, DS))
            for h in range(HV):
                kh = h % HK
                g = np.log1p(np.exp(al[h] + W[p + "ssm_dt.bias"][h])) * W[p + "ssm_a"][h]
                b = 1 / (1 + np.exp(-be[h]))
                S[l][h] *= np.exp(g)
                mem = S[l][h].T @ k[kh]
                delta = (v[h] - mem) * b
                S[l][h] += np.outer(k[kh], delta)
                o[h] = S[l][h].T @ q[kh] / np.sqrt(DS)
            o = np.array([rms(o[h], W[p + "ssm_norm.weight"]) * silu(z[h * DS:(h + 1) * DS]) for h in range(HV)]).reshape(-1)
            out = W[p + "ssm_out.weight"] @ o
        else:
            qkv = W[p + "attn_qkv.weight"] @ xb
            qf = qkv[:H * HD * 2]; kk = qkv[H * HD * 2:H * HD * 2 + HKV * HD]; vv = qkv[H * HD * 2 + HKV * HD:]
            q = [rope(rms(qf[h * 2 * HD:h * 2 * HD + HD], W[p + "attn_q_norm.weight"]), pos) for h in range(H)]
            gate = [qf[h * 2 * HD + HD:h * 2 * HD + 2 * HD] for h in range(H)]
            kh_ = [rope(rms(kk[h * HD:(h + 1) * HD], W[p + "attn_k_norm.weight"]), pos) for h in range(HKV)]
            KC[l].append([f16(x) for x in kh_]); VC[l].append([f16(vv[h * HD:(h + 1) * HD]) for h in range(HKV)])
            att = []
            for h in range(H):
                kvh = h // (H // HKV)
                sc = np.array([q[h] @ KC[l][t][kvh] for t in range(pos + 1)]) / np.sqrt(HD)
                w = np.exp(sc - sc.max()); w /= w.sum()
                a = sum(w[t] * VC[l][t][kvh] for t in range(pos + 1))
                att.append(a / (1 + np.exp(-gate[h])))
            out = W[p + "attn_output.weight"] @ np.concatenate(att)
        x = x + out
        xb = rms(x, W[p + "post_attention_norm.weight"])
        x = x + W[p + "ffn_down.weight"] @ (silu(W[p + "ffn_gate.weight"] @ xb) * (W[p + "ffn_up.weight"] @ xb))
logits = W["output.weight"] @ rms(x, W["output_norm.weight"])
np.savetxt(os.path.join(out_dir, "rif.txt"), logits, fmt="%.9g")
print("riferimento: argmax", int(np.argmax(logits)), "primi", np.round(logits[:4], 4))
