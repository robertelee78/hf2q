#!/usr/bin/env python3
"""Regenerate docs/storage-types.md from what `hf2q info` answers.

For each family it takes a real model header, stores one role's tensors as
another type, and asks `hf2q info` about the result. Files are sparse: no
weights are read or written.

    scripts/storage_types.py HF2Q qwen35=A.gguf qwen35moe=B.gguf gemma4=C.gguf \\
        deepseek4=D-00001-of-0000N.gguf deepseek41=E-00001-of-0000N.gguf \\
        > docs/storage-types.md

Every model must be one that `hf2q info` accepts as it is.
"""
import glob, os, re, struct, subprocess, sys, tempfile

# name: (id, values per block, bytes per block)
TYPES = {
    "F32": (0, 1, 4), "F16": (1, 1, 2), "BF16": (30, 1, 2),
    "Q8_0": (8, 32, 34), "Q6_K": (14, 256, 210), "Q5_K": (13, 256, 176),
    "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24), "Q4_K": (12, 256, 144),
    "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20), "Q3_K": (11, 256, 110),
    "Q2_K": (10, 256, 84), "IQ4_NL": (20, 32, 18), "IQ4_XS": (23, 256, 136),
    "IQ3_S": (21, 256, 110), "IQ3_XXS": (18, 256, 104), "IQ2_S": (22, 256, 82),
    "IQ2_XS": (17, 256, 74), "IQ2_XXS": (16, 256, 66), "IQ1_M": (29, 256, 56),
    "IQ1_S": (19, 256, 50),
    "Q2_0": (42, 64, 18), "Q1_0": (41, 128, 18), "TQ1_0": (34, 256, 54), "TQ2_0": (35, 256, 66),
    "MXFP4": (39, 32, 17), "NVFP4": (40, 64, 36),
    "F64": (28, 1, 8),
}
BY_ID = {v[0]: v for v in TYPES.values()} | {24: (24, 1, 1), 25: (25, 1, 2), 26: (26, 1, 4), 27: (27, 1, 8)}
ROLES = [
    ("token embedding", r"token_embd\.weight"),
    ("output head", r"output\.weight"),
    ("attention and state-space matrices", r"blk\.\d+\.(attn|ssm|indexer|index).*\.weight"),
    ("feed-forward matrices", r"blk\.\d+\.ffn_(gate|up|down)\.weight"),
    ("expert matrices", r"blk\.\d+\.ffn_.*_exps\.weight"),
    ("shared-expert matrices", r"blk\.\d+\.ffn_.*_shexp\.weight"),
    ("expert router", r"blk\.\d+\.ffn_gate_inp\.weight"),
    ("Engram table", r"per_layer_token_embd\.weight"),
    ("norms and other vectors", None),
]
FIXED_BY = {"deepseek41": "R5"}


class Shard:
    def __init__(self, path):
        self.name, self.size = os.path.basename(path), os.path.getsize(path)
        with open(path, "rb") as f:
            self.f = f
            magic, _, count, pairs = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF", path
            self.align = 32
            for _ in range(pairs):
                key, kind = self.text(), self.u32()
                value = self.value(kind)
                if key == b"general.alignment":
                    self.align = value
            split = f.tell()
            self.tensors = []
            for _ in range(count):
                name = self.text().decode()
                dims = struct.unpack("<%dQ" % (n := self.u32()), f.read(8 * n))
                self.tensors.append((name, dims, self.u32(), struct.unpack("<Q", f.read(8))[0]))
            self.data = self.pad(f.tell())
            f.seek(0)
            self.head = f.read(split)
        del self.f
        self.tensors.sort(key=lambda t: t[3])

    def u32(self):
        return struct.unpack("<I", self.f.read(4))[0]

    def text(self):
        return self.f.read(struct.unpack("<Q", self.f.read(8))[0])

    def value(self, kind):
        size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if kind == 8:
            return self.text()
        if kind == 9:
            inner, count = struct.unpack("<IQ", self.f.read(12))
            if inner in (8, 9):
                for _ in range(count):
                    self.value(inner)
            else:
                self.f.seek(count * size[inner], 1)
            return None
        return int.from_bytes(self.f.read(size[kind]), "little")

    def pad(self, n):
        return (n + self.align - 1) // self.align * self.align

    def write(self, folder, swapped, kind):
        """The same shard with `swapped` tensors stored as `kind`."""
        table, offset = b"", 0
        for name, dims, stored, _ in self.tensors:
            stored = TYPES[kind][0] if name in swapped else stored
            _, block, size = BY_ID[stored]
            total = size
            for i, d in enumerate(dims):
                total *= d // block if i == 0 else d
            raw = name.encode()
            table += struct.pack("<Q", len(raw)) + raw + struct.pack("<I%dQIQ" % len(dims), len(dims), *dims, stored, offset)
            offset = self.pad(offset + total)
        with open(os.path.join(folder, self.name), "wb") as f:
            f.write(self.head + table)
            f.truncate(self.pad(f.tell()) + offset)


def verdict(hf2q, model):
    with tempfile.TemporaryDirectory() as state:
        run = subprocess.run([hf2q, "--state-root", state, "info", "--model", model], capture_output=True, text=True)
    lines = [l for l in (run.stdout + run.stderr).splitlines() if l.strip()]
    support = next((l for l in lines if l.startswith("Serve support:")), lines[-1] if lines else "no answer")
    # Size is a question about this machine, not about the storage type.
    ok = "ready" in support or "GB of memory" in support
    return ok, support.removeprefix("Serve support: ").removeprefix("rejected — ")


def family(hf2q, name, first):
    files = sorted(glob.glob(re.sub(r"-00001-of-", "-*-of-", first))) if "-00001-of-" in first else [first]
    shards = [Shard(f) for f in files]
    tensors = [t for s in shards for t in s.tensors]
    dims = {t[0]: t[1] for t in tensors}
    matrices = {t[0]: t[1] for t in tensors if len(t[1]) > 1}
    rows, taken = [], set()
    for role, pattern in ROLES:
        if pattern:
            members = {n for n in matrices if re.fullmatch(pattern, n)} - taken
            taken |= members
        else:
            members = {t[0] for t in tensors if len(t[1]) == 1}
        if not members:
            continue
        yes, no = [], {}
        for kind, (_, block, _) in TYPES.items():
            fits = {n for n in members if dims[n][0] % block == 0}
            if not fits or (pattern is None and block > 1):
                continue
            with tempfile.TemporaryDirectory() as folder:
                for shard in shards:
                    shard.write(folder, fits, kind)
                ok, why = verdict(hf2q, os.path.join(folder, os.path.basename(first)))
            assert "incomplete" not in why and "exceeds" not in why, f"wrong size for {kind}: {why}"
            yes.append(kind) if ok else no.setdefault(kind, why)
            print(name, role, kind, ok, "" if ok else why[:160], file=sys.stderr)
        rows.append((role, yes, no))
    ok, why = verdict(hf2q, first)
    assert ok, f"{first} is not accepted as it is: {why}"
    return rows


def main():
    hf2q, models = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    print("# Which storage types each model family runs\n")
    print("Generated by `scripts/storage_types.py` from what `hf2q info` answers, which is")
    print("the check `hf2q serve` makes. Do not edit it by hand; run the script again after")
    print("a change to a reader or a kernel. \"Fixed by\" names the ADR-066 story.\n")
    print("A type is listed as not run when one role stored that way makes hf2q refuse the")
    print("file. \"Not read\" means the GGUF reader does not know the type for any family.")
    print("Integer types hold small lookup tables, never weights, and are left out.\n")
    print("\"Runs\" says that hf2q computes the file, not that a very small quantization is still")
    print("a good model. Qwen3.6-35B-A3B at IQ1_M loads and answers but is not reliable for coding")
    print("with tools: it often puts quotes inside file paths, and does so in a peer engine too.\n")
    unread = set()
    for name, first in models:
        print(f"## {name}\n\n| Tensors | Runs | Read, not run | Fixed by |\n| --- | --- | --- | --- |")
        for role, yes, no in family(hf2q, name, first):
            read = [k for k, why in no.items() if "cannot read" not in why]
            unread |= {k for k, why in no.items() if "cannot read" in why}
            fixed = FIXED_BY.get(name, "not planned") if read else "-"
            print(f"| {role} | {', '.join(yes)} | {', '.join(read) or 'none'} | {fixed} |")
        print()
    print("Not read for any family: " + ", ".join(sorted(unread)) + ".")


if __name__ == "__main__":
    main()
