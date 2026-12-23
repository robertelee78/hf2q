# `tests/fixtures/ppl-corpus/` — perplexity corpus

Holds the wikitext-2 raw test split as tokens. The file is generated locally by
`scripts/fetch_wikitext2.sh` and never committed.

## Files

### `wikitext2-full.tokens`

- **Format:** raw little-endian `u32`
  stream, no header, no delimiters.
- **Source:** Stephen Merity/Salesforce `wikitext-2-raw-v1.zip`
  artifact, downloaded by `scripts/fetch_wikitext2.sh` from the
  llama.cpp CI HuggingFace mirror:
  `https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip`.
  The script locks the zip SHA-256 to
  `ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11`
  and extracts `wikitext-2-raw/wiki.test.raw`.
- **Generation:** `llama-tokenize --model <gguf> --file <wiki.test.raw>
  --no-bos --ids --log-disable`, parsed to little-endian `u32`.
  The installed llama.cpp tokenizer uses `--file`; it does not expose
  a `--prompt-file` alias.
- **Validation:** token count must be at least 280,000 and binary
  file size must be at least 1 MiB. SHA mismatch, tokenizer failure,
  or undersized output aborts the script.
- **Git:** `*.tokens` is ignored in this directory.
  Do not commit `wikitext2-full.tokens`.

One-line fetch example:

```bash
HF2Q_QWEN_VOCAB_GGUF=/path/to/qwen-tokenizer.gguf bash scripts/fetch_wikitext2.sh
```

The default cache is
`${XDG_CACHE_HOME:-$HOME/.cache}/hf2q/wikitext2`; override with
`--cache-dir <path>`. Use `--force` to redownload and rebuild after
inspecting a failed or stale cache entry.
