#!/usr/bin/env python3
"""Write the weight sample hf2q uses to recognise one checkpoint for --glp.

    python3 scripts/glp_weight_sample.py deepseek-ai/DeepSeek-V4.1-Flash-1214 REVISION OUT.weights

Reads small byte ranges of the original safetensors on Hugging Face: from every
layer, 16 rows x 64 values of each matrix a fine-tune normally changes. The
format is documented in src/inference/glp/checkpoint.rs.
"""
import concurrent.futures, json, re, struct, sys, time, urllib.request

# GGUF tensor name -> name in the original repository, after the layer prefix.
NAMES = [
    ("ssm_out", "linear_attn.out_proj"), ("attn_output", "self_attn.o_proj"),
    ("attn_q", "self_attn.q_proj"), ("attn_v", "self_attn.v_proj"),
    ("ffn_down", "mlp.down_proj"), ("ffn_down_shexp", "mlp.shared_expert.down_proj"),
    ("attn_output", "attn.wo_ud"), ("attn_q", "attn.wq_du"), ("attn_v", "attn.wv_dv"),
    ("attn_output_b", "attn.wo_b"), ("attn_q_a", "attn.wq_a"),
    ("ffn_down_shexp", "ffn.shared_experts.w2"),
]
ROWS, VALUES = 16, 64


def main(repo, revision, out):
    base = f"https://huggingface.co/{repo}/resolve/{revision}/"

    def get(name, start=None, size=None):
        headers = {} if start is None else {"Range": f"bytes={start}-{start + size - 1}"}
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(base + name, headers=headers), timeout=120) as r:
                    data = r.read()
                assert size is None or len(data) == size
                return data
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))

    files = json.loads(get("model.safetensors.index.json"))["weight_map"]
    headers = {}

    def tensor(name):
        file = files[name]
        if file not in headers:
            size = struct.unpack("<Q", get(file, 0, 8))[0]
            headers[file] = 8 + size, json.loads(get(file, 8, size))
        data, entries = headers[file]
        return file, data + entries[name]["data_offsets"][0], entries[name]["dtype"], entries[name]["shape"]

    def sample(item):
        layer, gguf, source = item
        file, start, dtype, (rows, width) = tensor(source + ".weight")
        first = rows // 3 // 64 * 64
        if dtype == "BF16":
            raw = get(file, start + first * width * 2, ((ROWS - 1) * width + VALUES) * 2)
            values = b"".join(raw[r * width * 2 :][: VALUES * 2] for r in range(ROWS))
        elif dtype == "F8_E4M3":  # one power-of-two scale per 32 x 32 block or larger
            sfile, sstart, _, (srows, swidth) = tensor(source + ".scale")
            raw = get(file, start + first * width, (ROWS - 1) * width + VALUES)
            values = b""
            for r in range(ROWS):
                line = (first + r) * srows // rows
                scale = get(sfile, sstart + line * swidth, swidth) if r == 0 or line != last else scale
                last = line
                for c in range(VALUES):
                    byte = raw[r * width + c]
                    exponent, mantissa = byte >> 3 & 15, byte & 7
                    value = (1 + mantissa / 8) * 2.0 ** (exponent - 7) if exponent else mantissa / 8 * 2.0**-6
                    value *= 2.0 ** (scale[c * swidth // width] - 127)
                    bits = struct.pack("<f", -value if byte & 128 else value)
                    assert bits[:2] == b"\0\0"  # exact in BF16
                    values += bits[2:]
        else:
            sys.exit(f"{source} is {dtype}; add how to read it")
        name = f"blk.{layer}.{gguf}.weight".encode()
        return struct.pack("<B", len(name)) + name + struct.pack("<III", width, rows, first) + values

    items = []
    for name in files:
        match = re.fullmatch(r"(?:model\.(?:language_model\.|llm\.)?)?layers\.(\d+)\.(.+)\.weight", name)
        items += [(int(match[1]), g, name[: -len(".weight")]) for g, s in NAMES if match and match[2] == s]
    for source in {files[i[2] + ".weight"]: i for i in items}.values():
        tensor(source[2] + ".weight")
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        records = list(pool.map(sample, sorted(items)))
    with open(out, "wb") as file:
        file.write(b"".join(records))
    print(f"{out}: {len(records)} matrices, {len(records) * ROWS * VALUES} values")


if __name__ == "__main__":
    main(*sys.argv[1:])
