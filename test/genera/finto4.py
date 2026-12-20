# Finto modello "qwen4exp" piccolissimo (pesi casuali): 2 parti + file engram a parte, BF16/F32/Q8_0/IQ4_NL.
# Calcola i logit di riferimento con numpy seguendo llama.cpp qwen4exp.cpp. Uso: python finto4.py <cartella> <ids>
import sys, struct, os, numpy as np

out_dir, ids = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
rng = np.random.default_rng(7)
D, L, HC, HCLR = 64, 4, 4, 16
H, HKV, HD, NROT, BASE, SECT = 4, 2, 32, 16, 10000.0, [3, 3, 2, 0]
KCONV, DS, HK, HV = 4, 16, 2, 4
DIN = HV * DS; CONV = DIN + 2 * HK * DS
NE, NU, FFE, FFS, WSCALE = 8, 2, 32, 32, 2.5
PLE_L, PLE_N, PLE_PER, PLE_K = 1, 3, 1, 3
PLE_T = (PLE_N - 1) * PLE_PER; PLE_DIM = D // PLE_T
PLE_VOC = [101, 103]; PLE_OFF = list(np.cumsum([0] + PLE_VOC[:-1]))
PLE_MULT = [int(x) | 1 for x in rng.integers(1, 2**62, size=PLE_N)]
EPS = 1e-6
IDX_H, IDX_D, KP, TOPK = 2, 24, 4, 8

def bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}
b2u = bytes_to_unicode()
tokens = [b2u[b] for b in range(256)] + ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"]
ttype = [1] * 256 + [3, 3, 3, 4, 4]; V = len(tokens); EOS = 257

def f16(x): return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float64)   # i motori tengono K e V in FP16

def f16(x): return np.float16(x).astype(np.float32)
def bf16(a):
    u = a.astype(np.float32).view(np.uint32); u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return u.tobytes(), (u.astype(np.uint32) << 16).view(np.float32)
def q8(a):
    a = a.reshape(-1, 32); out = bytearray(); deq = np.zeros_like(a, dtype=np.float32)
    for i, blk in enumerate(a):
        d = np.abs(blk).max() / 127 or 1.0; dh = np.float16(d); q = np.clip(np.round(blk / np.float32(dh)), -127, 127).astype(np.int8)
        out += dh.tobytes() + q.tobytes(); deq[i] = q.astype(np.float32) * np.float32(dh)
    return bytes(out), deq.reshape(-1)
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
def iq4(a):
    a = a.reshape(-1, 32); out = bytearray(); deq = np.zeros_like(a, dtype=np.float32)
    for i, blk in enumerate(a):
        d = np.abs(blk).max() / 127 or 1.0; dh = np.float16(d)
        idx = np.abs(blk[:, None] / np.float32(dh) - KV[None, :]).argmin(1)
        out += dh.tobytes() + bytes((idx[:16] | (idx[16:] << 4)).astype(np.uint8)); deq[i] = KV[idx] * np.float32(dh)
    return bytes(out), deq.reshape(-1)

T = {}
def add(nome, dims, tipo, a):
    if os.environ.get("TUTTOBF16") and tipo in (8, 20): tipo = 30
    if tipo == 0: data, f = a.astype(np.float32).tobytes(), a.astype(np.float32).reshape(-1)
    elif tipo == 30: data, f = bf16(a.reshape(-1))
    elif tipo == 8: data, f = q8(a.reshape(-1))
    else: data, f = iq4(a.reshape(-1))
    T[nome] = (tipo, dims, data, f)
def mat(nome, rows, cols, s=0.15, tipo=30): add(nome, [cols, rows], tipo, rng.standard_normal((rows, cols)) * s)
def vec(nome, n, s=0.1, dims=None): add(nome, dims or [n], 0, np.ones(n) + rng.standard_normal(n) * s)

mat("token_embd.weight", V, D, 0.5, 8)
mat("output.weight", V, D, 0.2, 8)
vec("output_hc_norm.weight", D * HC, dims=[D, HC]); mat("output_hc_down.weight", HCLR, HC * D, 0.1); mat("output_hc_up.weight", HC * D, HCLR, 0.3)
add("per_layer_token_embd.weight", [PLE_DIM, sum(PLE_VOC)], 20, rng.standard_normal((sum(PLE_VOC), PLE_DIM)) * 0.5)
add("per_layer_token_embd.scale", [1], 0, np.array([0.7]))
for l in range(L):
    p = f"blk.{l}."
    for k in ("attn", "ffn"):
        vec(p + f"hc_{k}_norm.weight", D * HC, dims=[D, HC]); mat(p + f"hc_{k}_up.weight", HC * D, HCLR, 0.3)
        if l == 0: mat(p + f"hc_{k}_down.weight", HCLR, HC * D, 0.1); mat(p + f"hc_{k}_inject.weight", HC, HC * D, 0.1)
        else: mat(p + f"hc_{k}_down_inject.weight", HCLR + HC, HC * D, 0.1)
    if (l + 1) % 4 != 0:
        mat(p + "attn_qkv.weight", CONV, D); mat(p + "attn_gate.weight", DIN, D)
        mat(p + "ssm_beta.weight", HV, D); mat(p + "ssm_alpha.weight", HV, D)
        add(p + "ssm_dt.bias", [HV], 0, rng.standard_normal(HV)); add(p + "ssm_a", [HV], 0, -np.exp(rng.standard_normal(HV) * 0.5))
        add(p + "ssm_conv1d.weight", [KCONV, CONV], 0, rng.standard_normal((CONV, KCONV)) * 0.4)
        vec(p + "ssm_norm.weight", DS); mat(p + "ssm_out.weight", D, DIN)
    else:
        mat(p + "attn_q.weight", H * HD * 2, D); mat(p + "attn_k.weight", HKV * HD, D); mat(p + "attn_v.weight", HKV * HD, D)
        mat(p + "attn_output.weight", D, H * HD); vec(p + "attn_q_norm.weight", HD); vec(p + "attn_k_norm.weight", HD)
        mat(p + "indexer.q_proj.weight", IDX_H * IDX_D, D, 0.3); mat(p + "indexer.k_proj.weight", IDX_D, D, 0.3)
        vec(p + "indexer.q_norm.weight", IDX_D); vec(p + "indexer.k_norm.weight", IDX_D)
    mat(p + "ffn_gate_inp.weight", NE, D, 0.5)
    add(p + "ffn_gate_exps.weight", [D, FFE, NE], 8, rng.standard_normal((NE * FFE, D)) * 0.15)
    add(p + "ffn_up_exps.weight", [D, FFE, NE], 8, rng.standard_normal((NE * FFE, D)) * 0.15)
    add(p + "ffn_down_exps.weight", [FFE, D, NE], 8, rng.standard_normal((NE * D, FFE)) * 0.15)
    add(p + "ffn_gate_inp_shexp.weight", [D], 0, rng.standard_normal(D) * 0.2)
    mat(p + "ffn_gate_shexp.weight", FFS, D); mat(p + "ffn_up_shexp.weight", FFS, D); mat(p + "ffn_down_shexp.weight", D, FFS)
    if l == PLE_L:
        mat(p + "ple_key.weight", HC * D, D); mat(p + "ple_value.weight", D, D)
        for k in ("key", "query", "conv"): vec(p + f"ple_norm_{k}.weight", D * HC, dims=[D, HC])
        add(p + "ple_conv1d.weight", [PLE_K, 1, HC * D], 0, rng.standard_normal((HC * D, PLE_K)) * 0.4)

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
        for a in arr: r += s_str(a) if et == 8 else struct.pack('<Q', a) if et == 10 else struct.pack('<i', a)
    return r
def scrivi(path, kvs, nomi):
    al = 32; head = b'GGUF' + struct.pack('<IQQ', 3, len(nomi), len(kvs)) + b''.join(kvs)
    off = 0; infos = b''; datas = []
    for n in nomi:
        t, dims, data, _ = T[n]
        infos += s_str(n) + struct.pack('<I', len(dims)) + b''.join(struct.pack('<Q', d) for d in dims) + struct.pack('<IQ', t, off)
        pad = (-len(data)) % al; datas.append(data + b'\0' * pad); off += len(data) + pad
    h = head + infos; h += b'\0' * ((-len(h)) % al)
    with open(path, 'wb') as f: f.write(h); f.write(b''.join(datas))

A = "qwen4exp"
meta = [kv("general.architecture", 8, A), kv("general.name", 8, "finto4"),
        kv(f"{A}.block_count", 4, L), kv(f"{A}.embedding_length", 4, D),
        kv(f"{A}.attention.head_count", 4, H), kv(f"{A}.attention.head_count_kv", 4, HKV),
        kv(f"{A}.attention.key_length", 4, HD), kv(f"{A}.attention.layer_norm_rms_epsilon", 6, EPS),
        kv(f"{A}.rope.dimension_count", 4, NROT), kv(f"{A}.rope.freq_base", 6, BASE), kv(f"{A}.rope.dimension_sections", 9, (5, SECT)),
        kv(f"{A}.ssm.conv_kernel", 4, KCONV), kv(f"{A}.ssm.state_size", 4, DS), kv(f"{A}.ssm.group_count", 4, HK),
        kv(f"{A}.ssm.time_step_rank", 4, HV), kv(f"{A}.ssm.inner_size", 4, DIN),
        kv(f"{A}.hyper_connection.count", 4, HC), kv(f"{A}.hyper_connection.low_rank", 4, HCLR),
        kv(f"{A}.expert_count", 4, NE), kv(f"{A}.expert_used_count", 4, NU), kv(f"{A}.expert_weights_scale", 6, WSCALE),
        kv(f"{A}.attention.indexer.top_k", 4, TOPK), kv(f"{A}.attention.indexer.head_count", 4, IDX_H), kv(f"{A}.attention.indexer.key_length", 4, IDX_D),
        kv(f"{A}.attention.compress_ratios", 9, (5, [KP if (i + 1) % 4 == 0 else 0 for i in range(L)])), kv(f"{A}.context_length", 4, 64),
        kv(f"{A}.ple.layers", 9, (5, [PLE_L])), kv(f"{A}.ple.ngram_size", 4, PLE_N), kv(f"{A}.ple.heads_per_ngram", 4, PLE_PER),
        kv(f"{A}.ple.conv_kernel", 4, PLE_K), kv(f"{A}.ple.eos_token_id", 4, EOS), kv(f"{A}.embedding_length_per_layer_input", 4, PLE_DIM),
        kv(f"{A}.ple.layer_multipliers", 9, (10, PLE_MULT)), kv(f"{A}.ple.head_offsets", 9, (10, [int(x) for x in PLE_OFF])),
        kv(f"{A}.ple.head_vocab_sizes", 9, (10, PLE_VOC)),
        kv("tokenizer.ggml.model", 8, "gpt2"), kv("tokenizer.ggml.pre", 8, "qwen4"),
        kv("tokenizer.ggml.tokens", 9, (8, tokens)), kv("tokenizer.ggml.token_type", 9, (5, ttype)),
        kv("tokenizer.ggml.merges", 9, (8, [])), kv("tokenizer.ggml.eos_token_id", 4, EOS)]
for l in range(L):
    p = f"blk.{l}."
    if p + "ssm_beta.weight" in T:
        tb, db, xb_, fb = T[p + "ssm_beta.weight"]; ta, da, xa_, fa = T[p + "ssm_alpha.weight"]
        T[p + "ssm_beta_alpha.weight"] = (tb, [db[0], db[1] + da[1]], xb_ + xa_, np.concatenate([fb, fa]))
nomi = [n for n in T if not n.startswith("per_layer") and not n.endswith(("ssm_beta.weight", "ssm_alpha.weight"))]; h = len(nomi) // 2
scrivi(os.path.join(out_dir, "finto4-00001-of-00002.gguf"), meta + [kv("split.count", 2, 2)], nomi[:h])
scrivi(os.path.join(out_dir, "finto4-00002-of-00002.gguf"), [kv("split.count", 2, 2)], nomi[h:])
scrivi(os.path.join(out_dir, "finto4-engram.gguf"), [kv("general.architecture", 8, A)], ["per_layer_token_embd.weight", "per_layer_token_embd.scale"])

# ------------------------------------------------------------- riferimento numpy (float64)
W = {n: v[3].astype(np.float64) for n, v in T.items()}
def M(n, rows=None):
    t = T[n]; cols = t[1][0]; return W[n].reshape(-1, cols)
def rms(x, w): return x / np.sqrt(np.mean(x * x) + EPS) * w
def silu(x): return x / (1 + np.exp(-x))
def sig(x): return 1 / (1 + np.exp(-x))
def l2(x): return x / np.sqrt(np.sum(x * x) + EPS)
inv = 1.0 / BASE ** (2.0 * np.arange(NROT // 2) / NROT)
def rope(v, p):
    v = v.copy(); h = NROT // 2; sect = sum(SECT)
    pos = np.array([p if ((s % 3 == 1 and s < 3 * SECT[1]) or (s % 3 == 2 and s < 3 * SECT[2]) or (s % 3 == 0 and s < 3 * SECT[0])) else 0
                    for s in [i % sect for i in range(h)]], dtype=np.float64)
    a = pos * inv; c, s = np.cos(a), np.sin(a); x0, x1 = v[:h].copy(), v[h:NROT].copy()
    v[:h] = x0 * c - x1 * s; v[h:NROT] = x0 * s + x1 * c; return v
def mix(res, pre, inject=True):
    wn = W[pre + "norm.weight"].reshape(HC, D)
    xn = np.array([rms(res[c], wn[c]) for c in range(HC)]).reshape(-1)
    if pre + "down_inject.weight" in W:
        li = M(pre + "down_inject.weight") @ xn / HC; lo, inj = li[:HCLR], li[HCLR:]
    else:
        lo = M(pre + "down.weight") @ xn / HC
        inj = M(pre + "inject.weight") @ xn / HC if pre + "inject.weight" in W else None
    g = M(pre + "up.weight") @ silu(lo)
    mixed = (xn * sig(g)).reshape(HC, D).sum(0) / HC
    return mixed, inj
def combine(res, out, inj): return res + (2 * sig(inj))[:, None] * out[None, :]

conv_st = {l: np.zeros((KCONV - 1, CONV)) for l in range(L)}; S = {l: np.zeros((HV, DS, DS)) for l in range(L)}
KC = {l: [] for l in range(L)}; VC = {l: [] for l in range(L)}; IR = {l: [] for l in range(L)}; PK = {l: [] for l in range(L)}
NSEL = []
ple_hist = []   # valori "normalized" dei token precedenti
tab = M("per_layer_token_embd.weight")
for pos, tok in enumerate(ids):
    res = np.tile(M("token_embd.weight")[tok], (HC, 1))
    for l in range(L):
        p = f"blk.{l}."
        if l == PLE_L:
            ctx = [tok]; cut = False
            for s in range(1, PLE_N):
                t = -1 if cut or pos - s < 0 else ids[pos - s]
                cut = cut or t < 0 or t == EOS; ctx.append(EOS if cut else t)
            emb = np.zeros(D)
            for n in range(2, PLE_N + 1):
                mixed = (ctx[0] * PLE_MULT[0]) % 2**64
                for j in range(1, n): mixed ^= (ctx[j] * PLE_MULT[j]) % 2**64
                for g in range(PLE_PER):
                    h = (n - 2) * PLE_PER + g; row = mixed % PLE_VOC[h] + int(PLE_OFF[h])
                    emb[h * PLE_DIM:(h + 1) * PLE_DIM] = tab[row]
            emb *= W["per_layer_token_embd.scale"][0]
            key = (M(p + "ple_key.weight") @ emb).reshape(HC, D); val = M(p + "ple_value.weight") @ emb
            nk = W[p + "ple_norm_key.weight"].reshape(HC, D); nq = W[p + "ple_norm_query.weight"].reshape(HC, D); nc = W[p + "ple_norm_conv.weight"].reshape(HC, D)
            gated = np.zeros((HC, D)); normd = np.zeros((HC, D))
            for c in range(HC):
                sc = np.dot(rms(key[c], nk[c]), rms(res[c], nq[c])) / np.sqrt(D)
                gt = sig(np.sign(sc) * np.sqrt(max(abs(sc), 1e-6)))
                gated[c] = val * gt; normd[c] = rms(gated[c], nc[c])
            x_all = ple_hist + [normd.reshape(-1)]; ple_hist.append(normd.reshape(-1))
            wc = W[p + "ple_conv1d.weight"].reshape(HC * D, PLE_K); t = len(x_all) - 1
            co = np.zeros(HC * D)
            for k in range(PLE_K):
                idx = t - (PLE_K - 1 - k) * PLE_N
                if idx >= 0: co += wc[:, k] * x_all[idx]
            res = res + gated + silu(co).reshape(HC, D)
        xb, inj = mix(res, p + "hc_attn_")
        if (l + 1) % 4 != 0:
            mixv = M(p + "attn_qkv.weight") @ xb; z = M(p + "attn_gate.weight") @ xb
            be = M(p + "ssm_beta.weight") @ xb; al = M(p + "ssm_alpha.weight") @ xb
            win = np.vstack([conv_st[l], mixv]); conv_st[l] = win[1:]
            y = silu(np.sum(win.T * M(p + "ssm_conv1d.weight"), axis=1))
            q = np.array([l2(r) for r in y[:HK * DS].reshape(HK, DS)]); k = np.array([l2(r) for r in y[HK * DS:2 * HK * DS].reshape(HK, DS)])
            v = y[2 * HK * DS:].reshape(HV, DS); o = np.zeros((HV, DS))
            for h in range(HV):
                kh = h % HK
                g = np.log1p(np.exp(al[h] + W[p + "ssm_dt.bias"][h])) * W[p + "ssm_a"][h]
                S[l][h] *= np.exp(g); delta = (v[h] - S[l][h].T @ k[kh]) * sig(be[h])
                S[l][h] += np.outer(k[kh], delta); o[h] = S[l][h].T @ q[kh] / np.sqrt(DS)
            o = np.array([rms(o[h], W[p + "ssm_norm.weight"]) * sig(z[h * DS:(h + 1) * DS]) for h in range(HV)]).reshape(-1)
            out = M(p + "ssm_out.weight") @ o
        else:
            qf = M(p + "attn_q.weight") @ xb; kk = M(p + "attn_k.weight") @ xb; vv = M(p + "attn_v.weight") @ xb
            q = [rope(rms(qf[h * 2 * HD:h * 2 * HD + HD], W[p + "attn_q_norm.weight"]), pos) for h in range(H)]
            gate = [qf[h * 2 * HD + HD:h * 2 * HD + 2 * HD] for h in range(H)]
            KC[l].append([f16(rope(rms(kk[h * HD:(h + 1) * HD], W[p + "attn_k_norm.weight"]), pos)) for h in range(HKV)])
            VC[l].append([f16(vv[h * HD:(h + 1) * HD]) for h in range(HKV)])
            IR[l].append(M(p + "indexer.k_proj.weight") @ xb)
            if (pos + 1) % KP == 0:
                j = (pos + 1) // KP - 1
                PK[l].append(rope(rms(np.mean(IR[l][j * KP:(j + 1) * KP], axis=0), W[p + "indexer.k_norm.weight"]), j * KP))
            nv = (pos + 1) // KP; budget = TOPK // KP
            if nv <= budget: sel = list(range(pos + 1))
            else:
                iq = (M(p + "indexer.q_proj.weight") @ xb).reshape(IDX_H, IDX_D)
                iq = [rope(rms(iq[h], W[p + "indexer.q_norm.weight"]), pos) for h in range(IDX_H)]
                score = np.array([sum(max(0.0, iq[h] @ PK[l][j]) for h in range(IDX_H)) / np.sqrt(IDX_D) for j in range(nv)])
                top = sorted(np.argsort(-score, kind="stable")[:budget])
                sel = [j * KP + m for j in top for m in range(KP)] + list(range(nv * KP, pos + 1))
            NSEL.append(len(sel))
            att = []
            for h in range(H):
                kvh = h // (H // HKV)
                sc = np.array([q[h] @ KC[l][t][kvh] for t in sel]) / np.sqrt(HD)
                w = np.exp(sc - sc.max()); w /= w.sum()
                att.append(sum(w[i] * VC[l][t][kvh] for i, t in enumerate(sel)) * sig(gate[h]))
            out = M(p + "attn_output.weight") @ np.concatenate(att)
        res = combine(res, out, inj)
        xb, inj = mix(res, p + "hc_ffn_")
        lg = M(p + "ffn_gate_inp.weight") @ xb; pr = np.exp(lg - lg.max()); pr /= pr.sum()
        top = np.argsort(-pr)[:NU]; wsum = pr[top].sum()
        ge = M(p + "ffn_gate_exps.weight"); ue = M(p + "ffn_up_exps.weight"); de = M(p + "ffn_down_exps.weight")
        out = np.zeros(D)
        for e in top:
            hh = silu(ge[e * FFE:(e + 1) * FFE] @ xb) * (ue[e * FFE:(e + 1) * FFE] @ xb)
            out += de[e * D:(e + 1) * D] @ hh * (pr[e] / wsum * WSCALE)
        hs = silu(M(p + "ffn_gate_shexp.weight") @ xb) * (M(p + "ffn_up_shexp.weight") @ xb)
        out += (M(p + "ffn_down_shexp.weight") @ hs) * sig(W[p + "ffn_gate_inp_shexp.weight"] @ xb)
        res = combine(res, out, inj)
    head, _ = mix(res, "output_hc_", False)
logits = M("output.weight") @ head
np.savetxt(os.path.join(out_dir, "rif.txt"), logits, fmt="%.9g")
print("celle guardate per token:", NSEL); print("riferimento: argmax", int(np.argmax(logits)), np.round(logits[:4], 4))
