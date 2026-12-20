# The `.ggufz` file format (version 1, magic `GGZ1`)

`.ggufz` is a **lossless** container for a GGUF file. Every BF16 tensor is stored with its 8-bit exponent
Huffman-coded and its sign + 7-bit mantissa kept as one raw byte; everything else in the GGUF file (header, metadata,
tensor infos, F32 / quantized tensors, padding) is copied byte for byte. Decompressing gives back a file that is
**identical** to the original, so any GGUF reader can use it after decompression, and the inverenza-z engines can use
it directly, decoding one row at a time while multiplying.

Reference implementation: `zip/Program.cs` (class `Gz`). It reads tensors in 512 MB pieces, so tensors larger
than 2 GB work too. The engines read it in `Modello.Carica` and decode with `comune/DecodZ.cs`.

## Conventions

- All integers are **little-endian**. `u8`, `i32`, `i64` are 1, 4 and 8 bytes.
- "Original file" = the `.gguf` the `.ggufz` was made from. Offsets are byte offsets in the original file.
- BF16 weight, as the 16-bit little-endian value `u`: `s eeeeeeee mmmmmmm` (bit 15 sign, bits 14–7 exponent, bits 6–0 mantissa).

## Layout

```
Header
  u8[4]  magic            "GGZ1"
  i64    original_length  size of the original .gguf in bytes
  i32    region_count

region_count × Region       (in file order; they are contiguous and cover [0, original_length) exactly)
```

### Region

```
  u8     kind     0 = raw, 1 = BF16
  i64    offset   where the region starts in the original file (= sum of the lengths of the previous regions)
  i64    length   length in the original file, in bytes
```

**Raw region (kind 0):** followed by `length` bytes, copied as they are.

**BF16 region (kind 1):** one BF16 tensor of `length / 2` weights. Followed by:

```
  u8[256] code_length     Huffman code length of each exponent value 0..255 (0 = value not present, max 16)
  i32     chunk_count
  chunk_count × Chunk
```

```
Chunk
  i32     count           weights in this chunk (4 194 304 = 4 Mi, the last chunk may be shorter)
  i32     exp_bytes       length of the exponent bit stream in bytes
  u8[exp_bytes]           exponent bit stream
  u8[count]               sign + mantissa, one byte per weight: (s << 7) | m
```

Chunks are independent, so they can be encoded and decoded in parallel. Chunk `c` holds weights
`c × 4 Mi … c × 4 Mi + count − 1` of the tensor.

## Which tensors become BF16 regions

Every tensor of GGUF type **30 (BF16)**. Its region starts at `data_start + tensor_offset`
(`data_start` = end of the tensor infos rounded up to `general.alignment`, default 32) and is `n_elements × 2` bytes long.
All the bytes between and around BF16 tensors become raw regions. A file with no BF16 tensor is rejected.

## Huffman code

- One code per tensor, built from the histogram of the 256 exponent values of that tensor.
- Code lengths are limited to **16 bits**: if the Huffman tree is deeper, the encoder halves every non-zero
  frequency (keeping at least 1) and builds the tree again. A decoder only needs `code_length`.
- If only one exponent value occurs, it gets length 1 (code `0`).
- **Canonical codes:** take the symbols with `code_length > 0`, sorted by (length, symbol value). The first gets code 0;
  each next one gets `(previous code + 1) << (its length − previous length)`.
- **Bit stream:** codes are written most significant bit first, one after the other; the last byte is padded with zero bits.

## Decoding one weight

```
read the next code from the bit stream → exponent e
b = sign_mantissa[i]
u = ((b & 0x80) << 8) | (e << 7) | (b & 0x7F)      // BF16 value, written little-endian
```

The reference decoder peeks 16 bits and uses a 65 536-entry table `(symbol << 8) | length`; the engines use a faster
12-bit multi-symbol table and a per-row index of bit positions, built in memory when the model is loaded (they are not
stored in the file).

## Checking a file

`GgufZip verifica model.ggufz model.gguf` decompresses in memory and compares every byte with the original.
The automatic tests (`test/`) compress, verify and decompress small models and check that the engines produce exactly
the same logits from the `.gguf` and from the `.ggufz`.

## File naming

- A file in this format **must** use the `.ggufz` extension and start with the magic `GGZ1` (or a later magic listed
  under *Versions*).
- A file that does not follow this specification **must not** use the `.ggufz` extension, so that a `.ggufz` file is
  always a lossless copy that any reader can rebuild into the original `.gguf`, byte for byte.
- Keep the name of the original model and change only the extension, for example `Qwen3-4B-BF16.gguf` →
  `Qwen3-4B-BF16.ggufz`. Split models keep their part numbers: `…-00001-of-00002.ggufz`.
- Readers identify the format by the magic, not by the extension: a file without a known magic is not a `.ggufz`.

These are rules of the format, not of the code license (MIT): they keep `.ggufz` files recognizable and compatible
everywhere.

## Versions

| Magic | Changes |
|---|---|
| `GGZ1` | first version (the only one so far) |

A future incompatible change will use a new magic (`GGZ2`, …); readers must reject a magic they do not know.
