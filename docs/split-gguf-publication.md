# V4.1 split conversion outputs

Experimental V4.1 conversion requires `HF2Q_UNSAFE_EXPERIMENTS=1`; conversion and metadata inspection do not qualify the inference graph for serving.

```bash
HF2Q_UNSAFE_EXPERIMENTS=1 hf2q convert ./DeepSeek-V4.1-Flash-1017 \
  --quant mxfp4_moe-engram-mxfp8 -o ./v41.hf2q.json
hf2q info --model ./v41.hf2q.json
```

Text/default V4.1 outputs end in `.hf2q.json`. This is a regular JSON publication descriptor, not a GGUF with a misleading extension. The default includes the real vision projector; `--text-only` intentionally omits vision but still converts the DSpark companion when the source includes `mtp.*`. `--mmproj` still emits a standalone projector GGUF. `--mmproj-output` is rejected for a split bundle: its companion belongs to the selected immutable generation. Other model families retain their ordinary GGUF outputs.

## Complete generations

The descriptor selects one UUID generation below `.hf2q-split-generations/<logical-key>/`. A generation contains:

- `model-00001-of-NNNNN.gguf`: full metadata and no tensors;
- whole-tensor body members, each at most 50,000,000,000 bytes including headers and alignment;
- the Engram tensor alone in the final member, exempt from that body cap;
- `mmproj.gguf` for paired output, with the exact catalog, text geometry, generation and embedded text-side projector digest validated;
- `dspark.gguf` when the source includes `mtp.*`, with original expert FP4 and lossless BF16/F32 dense values, bound to the same text generation;
- `dspark.source-receipt.json` and `dspark.gguf.tensor-conversion.json`, binding decoded dense values, original packed experts, validated text-only bias disposition and stored payloads;
- `manifest.hf2q.json`, listing the ordered text set, companion roles/compatibility and evidence files;
- optional `conversion.tensor-receipt.json` with observed original/stored bytes and member-local tensor destinations;
- an optional canonical `manifest.hf2q.json.receipt.json` when the source has a verified remote conversion identity.

The canonical conversion receipt binds the actual portable manifest file, not the metadata-only first shard and not a fictitious concatenated file. The public descriptor binds that manifest and optional receipt. The manifest binds payloads and evidence. This avoids circular hashes.

To upload or relocate the complete set, copy the selected generation's contents together. Its portable manifest resolves relative to its own directory. The native GGUF reader also accepts its canonical first member directly. A local publication descriptor is not portable without its private generation store.

## Commit and recovery

Conversion writes a private staging generation and records a durable recovery intent. Actual completed member seals and the manifest are checked before a no-replace generation install. One atomic descriptor rename is the only public commit; it occurs after all payloads, companions and receipts are durable. `--no-clobber` preserves an existing endpoint, including a racing unrelated arrival.

Interrupted pre-commit writes cannot expose a partial model. Recovery reclaims only recorded, identity-bound unpublished state; unknown or replaced files are preserved and recovery refuses. A failure after descriptor rename but before directory sync reports committed durability as unknown: it must not roll back or delete the potentially committed generation. Completed older generations remain available to snapshot readers; conversion does not garbage-collect them.

Discovery explicitly excludes `.hf2q-split-generations/` and `.hf2q-split-transactions/` before recursion. A public descriptor or portable manifest is one artifact, not one entry per shard/projector/receipt.

## Identity is not authentication

Discovery checks bounded manifest/receipt bindings and each member's stable identity and size. It does not rehash model weights. Declared set digests remain **unverified-local** membership, never legacy file-SHA or managed activation authority. Converter publication uses actual opaque full-file seals; projector fingerprints retain their separate complete-set content-hashing contract, while V4.1 serving names saved conversations after the retained files (headers, sizes, inodes and times) without reading the weights. A modified or swapped Engram table cannot inherit a first-shard digest as cache identity.

The DSpark companion is separately identified as `dspark-bf16-mxfp4-lossless`; that label does not make a reduced-precision text set lossless. Complete production Lossless qualification, DSpark generation and V4.1 serving remain separate gates.
