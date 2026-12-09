#!/usr/bin/env python3
"""Run pinned official Torch hash forward on exact retained GGUF metadata."""
import argparse, hashlib, importlib.util, json, struct, sys
from pathlib import Path
from types import SimpleNamespace
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, required=True, help='Pinned official inference/engram.py')
parser.add_argument('--metadata', type=Path, required=True, help='Complete pinned metadata-only GGUF shard1')
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
SOURCE, HEADER, OUTPUT = args.source, args.metadata, args.output
raw = SOURCE.read_bytes()
assert len(raw) == 8138
assert hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest() == 'a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7'
assert hashlib.sha256(HEADER.read_bytes()).hexdigest() == 'cc15d470afcb030558bbc4d8e2ccd840182e2e95de1a95198138efe63a5fd99f'
assert not OUTPUT.exists()
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
spec = importlib.util.spec_from_file_location('pinned_official_engram_l3', SOURCE)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

with HEADER.open('rb') as file:
    def unpack(fmt):
        count = struct.calcsize('<'+fmt)
        data = file.read(count)
        assert len(data) == count
        return struct.unpack('<'+fmt, data)[0]
    def string():
        length = unpack('Q'); data = file.read(length); assert len(data)==length
        return data.decode()
    def value(kind):
        if kind == 8: return string()
        if kind == 9:
            element = unpack('I'); length = unpack('Q')
            assert length < 2_000_000
            return [value(element) for _ in range(length)]
        return unpack({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[kind])
    assert file.read(4)==b'GGUF' and unpack('I')==3
    assert unpack('Q')==0
    metadata={}
    for _ in range(unpack('Q')):
        name=string(); metadata[name]=value(unpack('I'))

layers = metadata['deepseek41.ple.layers']
ngram = metadata['deepseek41.ple.ngram_size']
heads = metadata['deepseek41.ple.heads_per_ngram']
columns = (ngram-1)*heads
assert (layers,ngram,heads)==([1,14],4,8)
prime_tensor=torch.tensor(metadata['deepseek41.ple.head_vocab_sizes'],dtype=torch.int64).reshape(len(layers),ngram-1,heads)
offsets=torch.tensor(metadata['deepseek41.ple.head_offsets'],dtype=torch.int64).reshape(len(layers),columns)
bases=offsets[:,0].clone()
relative_offsets=offsets-bases[:,None]
multiplier_tensor=torch.tensor(metadata['deepseek41.ple.layer_multipliers'],dtype=torch.int64).reshape(len(layers),ngram)
token_map=torch.tensor(metadata['deepseek41.engram.token_map'],dtype=torch.int64)
pad_raw=metadata['deepseek41.engram.pad_token_id']
pad_compressed=int(token_map[pad_raw])

def new_state(batch, length):
    # Use exact pinned forward; only supply its constructor buffers from the
    # independently verified serialized metadata rather than deriving them again.
    state=module.NgramHashState.__new__(module.NgramHashState)
    torch.nn.Module.__init__(state)
    state.layout=SimpleNamespace(max_ngram_size=ngram)
    state.pad_id=pad_compressed
    state.register_buffer('primes',prime_tensor.clone(),persistent=False)
    state.register_buffer('offsets',relative_offsets.clone(),persistent=False)
    state.register_buffer('multipliers',multiplier_tensor.clone(),persistent=False)
    state.register_buffer('token_map',token_map.clone(),persistent=False)
    state.register_buffer('cache',torch.full((batch,length),module.NgramHashState.DEAD,dtype=torch.int64),persistent=False)
    return state

tokens = [0,1,1,2,128000,3,129264,4,5,5,128001,6,7,8,9,10,129279,11,12,13,14,15,16,17,18,19,20,21]
mask = [True]*len(tokens)
for index in (0,6,7,16,27): mask[index]=False
batch_tokens=[tokens,list(reversed(tokens))]
batch_masks=[mask,[not (index in (3,10,25)) for index in range(len(tokens))]]
ids=torch.tensor(batch_tokens,dtype=torch.int64)
live=torch.tensor(batch_masks,dtype=torch.bool)
whole_state=new_state(2,len(tokens))
whole=whole_state.forward(ids,0,live)+bases[None,None,:,None]
chunk_state=new_state(2,len(tokens)); chunks=[]; start=0
for count in (1,2,5,1,7,3,9):
    chunks.append(chunk_state.forward(ids[:,start:start+count],start,live[:,start:start+count])+bases[None,None,:,None]); start+=count
assert start==len(tokens) and torch.equal(torch.cat(chunks,dim=1),whole)
# A separate state for each sequence must match the batched original forward.
for sequence in range(2):
    single=new_state(1,len(tokens)).forward(ids[sequence:sequence+1],0,live[sequence:sequence+1])+bases[None,None,:,None]
    assert torch.equal(single[0],whole[sequence])
result={'schema':'hf2q.adr066-l3-hash-oracle.v1','authority':'actual pinned official NgramHashState.forward; serialized metadata buffers, no Rust candidate execution',
        'official_revision':'08c8657f02291e11b6f6b63e0e16014f8e748518','source_git_blob_sha1':'a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7','source_sha256':hashlib.sha256(raw).hexdigest(),
        'metadata_sha256':hashlib.sha256(HEADER.read_bytes()).hexdigest(),'torch':torch.__version__,'recipe_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'layers':layers,'ngram_size':ngram,'heads':heads,'row_id_layout':'batch,token,layer,ngram_then_head; global fused offsets',
        'chunk_lengths':[1,2,5,1,7,3,9],'tokens':batch_tokens,'live_mask':batch_masks,'expected_global_row_ids':whole.tolist(),
        'chunked_matches_whole':True,'independent_sequences_match_batch':True}
with OUTPUT.open('x') as file: json.dump(result,file,indent=2); file.write('\n')
print('Official Torch Engram oracle PASS:',OUTPUT,'SHA256',hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),flush=True)
