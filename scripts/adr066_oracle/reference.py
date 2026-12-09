"""Load verified upstream Python with narrowly scoped developer CPU shims."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import urllib.request

import torch
from . import kernels

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / "docs/research/adr066-reference-inventory.json"
MEMBERS = ("engram.py", "vision.py", "image_processor.py", "model.py", "kernel.py", "convert.py", "config.json")


def locked_sources(directory, download=False):
    """Verify all sources before executing any; kernel.py is reviewed, not imported."""
    directory = Path(directory)
    entry = json.loads(LOCK.read_text())["hub"]["official"]
    identities = {}
    for member in MEMBERS:
        path = directory / member
        identity = entry["files"][f"inference/{member}"]
        if not path.exists() and download:
            request = urllib.request.Request(
                f'https://huggingface.co/{entry["repo"]}/resolve/{entry["revision"]}/inference/{member}',
                headers={"User-Agent": "hf2q-ADR066-developer-oracle"})
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read(identity["size"] + 1)
            verify_source(data, identity, member)
            directory.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(data)
        data = path.read_bytes()
        verify_source(data, identity, member)
        identities[member] = {"git_blob_sha1": identity["git_blob_sha1"],
                              "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return {"repository": entry["repo"], "revision": entry["revision"], "files": identities,
            "inventory_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest()}


def verify_source(data, identity, member):
    kernels.require(len(data) == identity["size"], f"source size mismatch: {member}")
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    kernels.require(blob == identity["git_blob_sha1"], f"source identity mismatch: {member}")


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def reference(directory, token_map, download=False):
    """Upstream is process-global; restore modules, defaults and top-k on exit."""
    provenance = locked_sources(directory, download)
    names = ("kernel", "engram", "vision", "image_processor", "adr066_pinned_model")
    previous = {name: sys.modules.get(name) for name in names}
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        sys.modules["kernel"] = kernels
        engram = import_source("engram", Path(directory) / "engram.py")
        # Fixture map is explicit data, not a claim of tokenizer normalization.
        kernels.require(token_map and min(token_map) >= 0 and set(token_map) == set(range(max(token_map) + 1)),
                        "token map must cover a contiguous compressed vocabulary")
        engram.build_compressed_token_map = lambda _tokenizer: (list(token_map), max(token_map) + 1)
        import_source("vision", Path(directory) / "vision.py")
        image = import_source("image_processor", Path(directory) / "image_processor.py")
        model = import_source("adr066_pinned_model", Path(directory) / "model.py")

        def lookup(self, indices):
            # CPU embedding does not implement every float8 storage dtype. Gather
            # raw bytes, then reinterpret ONLY selected rows before dequantizing.
            mask = (indices < self.vocab_start_idx) | (indices >= self.vocab_end_idx)
            local = (indices - self.vocab_start_idx).masked_fill(mask, 0)
            values = self.weight.view(torch.uint8)[local].view(self.weight.dtype).float()
            scales = self.scale.view(torch.uint8)[local].view(self.scale.dtype).float()
            result = (values.unflatten(-1, (-1, self.block_size)) * scales.unsqueeze(-1)).flatten(-2)
            return result.to(torch.bfloat16).masked_fill(mask.unsqueeze(-1), 0)

        model.ParallelEngramEmbedding.forward = lookup
        with kernels.stable_selections():
            yield model, image, provenance
    finally:
        torch.set_default_dtype(old_dtype)
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
