"""ADR-069 F2 developer producer. Canonical subset of ADR-066 F3s, not v1 admission."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).with_name('qwen4_positions.json')
REVIEW = '97c8eeb519333127f79ba389f7e3a0715de7efacf7e2cdcdfbe6051f3462126e'
GATES = 'ddd0e06c50505553c87cc12b0cb47d511f8211707f7c45222600f094d1bbf613'
FREEZE_MERGE = '54bd98ffe7ea819c2768dbd73764facb79f86fd2'
POSITIONS = 'aaa8d26eab4b43ecdcf37fc029c16b46dea625aaa7858d4988a399dafc0c542b'
SOURCE = '17099056005d46fc69471006fb8e8a15fd625d4cecbd3296d1b4b1fbb9b744ac'
C2 = '3f4a5a6ee7c64b8981f673425568ad5ed9ee445d4901151b10d6e2ad8f21ace3'
MODE = 'qwen4exp-b2-t-eager-bf16-kv-bf16-gdn-f32-stable-v1'
REV = 'c93e56b88723044caa5fb44d752795e41f7a0cc8'
REPO = 'Qwen/Qwen4-35B-A3B'
LAYERS = tuple(range(3, 40, 4))
ROWS = 4
REAL = 1 << 20
PLANE = ROWS * 2 * 256 * 4
PAYLOAD = len(LAYERS) * 2 * PLANE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, limit, digest):
    with path.open('rb') as f:
        data = f.read(limit + 1)
    require(len(data) <= limit and sha(data) == digest, f'untrusted {path}')
    return data


def locks():
    policy = json.loads(read(POLICY, 8192, POSITIONS))
    fixtures = ROOT / 'scripts/fixtures'
    review = json.loads(read(fixtures / 'adr069-oracle-review.json', 1 << 20, REVIEW))
    read(fixtures / 'adr069-oracle.json', 1 << 20, review['recipe_sha256'])
    read(fixtures / 'adr069-gates.json', 1 << 20, GATES)
    research = ROOT / 'docs/research'
    source = json.loads(read(research / 'adr069-target-payload-receipt.json', 2 << 20, SOURCE))
    read(research / 'adr069-hub-lock.json', 2 << 20, source['lock_sha256'])
    require(source['repo'] == REPO and source['revision'] == REV == policy['hf_revision'], 'wrong source')
    return source


def _text(s):
    data = s.encode('ascii')
    return struct.pack('<Q', len(data)) + data


def _value(v):
    if isinstance(v, str):
        return struct.pack('<I', 8) + _text(v)
    if isinstance(v, tuple):
        signed = v[0] < 0
        return struct.pack('<IIQ', 9, 5 if signed else 4, len(v)) + struct.pack(
            '<' + ('i' if signed else 'I') * len(v), *v)
    return struct.pack('<II', 4, v)


def header(content):
    fields = {'graft.spec_version': 2, 'graft.mode': 'splice_regions', 'graft.kind': 'direct_kv',
              'general.base_model.0.repo_url': 'https://huggingface.co/' + REPO,
              'general.base_model.0.version': REV, 'graft.family': 'qwen4exp', 'graft.family_version': 1,
              'graft.source_sha256': SOURCE, 'graft.oracle_sha256': REVIEW,
              'graft.position_config_sha256': POSITIONS, 'graft.numeric_mode': MODE,
              'graft.quant_lane': 'qwen4exp-source-preserved:c2:' + C2,
              'graft.region_count': len(LAYERS), 'graft.content_sha256': content}
    tensors = bytearray()
    for ordinal, layer in enumerate(LAYERS):
        prefix = f'graft.region.{ordinal}.'
        region = dict(site='qwen4exp.qsa', role='always_visible', owner=(layer, 0), consumers=(layer, 0),
                      coordinates='qwen4exp.signed-thw.live0.v1', positions=tuple(range(-ROWS, 0)),
                      real_position_base=0, bank_start=0, real_start=ROWS, real_rows=REAL,
                      capacity=ROWS + REAL, heads=2, head_dim=256)
        fields.update((prefix + k, v) for k, v in region.items())
        for i, side in enumerate(('k', 'v')):
            tensors += _text(prefix + side)
            tensors += struct.pack('<IQQQIQ', 3, ROWS, 2, 256, 0, (2 * ordinal + i) * PLANE)
    data = bytearray(struct.pack('<4sIQQ', b'GGUF', 3, 2 * len(LAYERS), len(fields)))
    for k, v in fields.items():
        data += _text(k) + _value(v)
    data += tensors
    data += bytes(-len(data) % 32)
    return data


def validate(data, expected):
    """Only accept this producer's unique encoding. Rust independently parses the envelope."""
    require(PAYLOAD < len(data) <= PAYLOAD + 32768 and sha(data) == expected, 'bank digest or extent')
    payload = memoryview(data)[-PAYLOAD:]
    require(data[:-PAYLOAD] == header(sha(payload)), 'noncanonical or incompatible bank')
    for (bits,) in struct.iter_unpack('<I', payload):
        require(bits & 65535 == 0 and bits & 0x7f800000 != 0x7f800000, 'not lossless finite BF16')
    return payload


def export(bank):
    # The teacher uses [head,row,dim]. F3s wire order is [row,head,dim].
    require(tuple(bank) == LAYERS, 'missing or unordered QSA owner')
    payload = bytearray()
    for layer in LAYERS:
        k, v = bank[layer]
        for plane in (k, v):
            require(tuple(plane.shape) == (2, ROWS, 256), 'bank geometry')
            payload += plane.transpose(0, 1).float().numpy().astype('<f4', copy=False).tobytes()
    data = header(sha(payload)) + payload
    validate(data, sha(data))
    return data


def reload(payload):
    import torch
    words = torch.frombuffer(bytearray(payload), dtype=torch.float32)
    planes = words.view(len(LAYERS), 2, ROWS, 2, 256).transpose(2, 3).bfloat16()
    return dict(zip(LAYERS, planes.unbind(), strict=True))
