# Getting started: hf2q + omp

Run official Qwen3.8 locally with GLP, GCD, and PhantomKV, then code with
[omp](https://omp.sh). One model server, four inference slots, parallel agents.

**Before you start:** Apple Silicon, macOS 14 or newer, and 80 GiB free
for the first source download and conversion. Validation used 128 GiB
unified memory; four long conversations need more memory than one.

## 1. Install hf2q

```bash
curl -fsSL https://hf2q.us/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
hf2q setup --accept-defaults \
  --serve-host 127.0.0.1 --serve-port 8081 \
  --serve-scheduler inflight-batched --serve-max-slots 4
hf2q doctor
```

This saves a private, four-slot configuration, including on a setup rerun.
Read any failures reported by `doctor` before continuing.

## 2. Start the model · terminal 1

The first run downloads and converts the exact official checkpoint that
matches the GLP vector. hf2q handles downloading and caching:

```bash
hf2q convert Qwen/Qwen3.8-27B \
  --revision 1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0 \
  --quant q4_k_m --text-only \
  --output "$HOME/.local/share/hf2q/models/qwen3.8.gguf"
```

Download the small PhantomKV bank once:

```bash
curl -fL https://huggingface.co/jenerallee78/Qwen3.8-27B-hf2q-Q4_K_M/resolve/840dc4196706714939679630d137b04fb33c0c9f/Qwen3.8-27B-phantom-kv.gguf \
  -o "$HOME/.local/share/hf2q/models/qwen3.8-phantom-kv.gguf"
```

Start the server. Reuse this command next time:

```bash
hf2q serve "$HOME/.local/share/hf2q/models/qwen3.8.gguf" \
  --gcd \
  --glp https://huggingface.co/msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49/resolve/5f1be31cfde653f24fe74c71047433012b8ede9e/Qwen3.8-27B-abliterated-cyber-GLP-49-L10-58-a1.gguf \
  --kv-graft "$HOME/.local/share/hf2q/models/qwen3.8-phantom-kv.gguf"
```

These runtime modifiers target refusal suppression without editing model
weights. Omit the three flags for stock behavior. The setup is text-only.

Wait until the server is listening on `127.0.0.1:8081`. Leave this terminal
open.

## 3. Try a conversation · terminal 2

Open a new terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
hf2q chat --url http://127.0.0.1:8081
```

Ask “What is 12 × 13?” Wait for the answer, then type `/quit`.
Keep terminal 1 running for the remaining steps.

## 4. Install omp

```bash
curl -fsSL https://omp.sh/install | sh
```

No separate Node.js, Bun, Agentic Kit, or research services to install.

## 5. Connect omp to hf2q

Keep the server running, start `omp`, and paste this prompt:

```text
Add my local hf2q server to omp. Find my omp folder with `omp config path`.
In its models.yml, add this provider and keep everything else as it is:

providers:
  hf2q:
    baseUrl: http://127.0.0.1:8081/v1
    api: openai-completions
    auth: none
    discovery: { type: openai-models-list }
    compat: { extraBody: { response_format: { type: text } } }

In its config.yml, set these two and keep everything else as it is:

compaction:
  supersedeReads: false
  dropUseless: false

Then run `omp models refresh` and `omp models hf2q`, and show me the models it
found. If it found none, check that http://127.0.0.1:8081/v1/models answers.
```

omp asks hf2q which model is loaded, so there is no model name to type. It
takes the name, the context size, and whether the model reads pictures from
the server. This works with every chat model that hf2q serves.

If omp has no model yet that could run the prompt, put the provider into
`models.yml` and the two settings into `config.yml` yourself, and run
`omp models refresh`.

The last line of the provider asks for normal text, so that the default GCD
prose grammar cannot block tools. Tool calls keep their own grammar.

The two settings stop omp from replacing older tool results in a conversation,
for example when it reads a file again. Each time, hf2q would have to read
everything after that place again: often thousands of tokens, and more after
a long break. They apply to every model you use in omp.

## 6. Start coding

From your project directory:

```bash
omp
```

Type `/model` and pick the one listed under `hf2q`.

Try:

> Use four parallel read-only agents to inspect this project: structure,
> dependencies, tests, and documentation. Have each use file or shell tools,
> then combine their findings. Do not change files.

Look for four workers and actual tool results, not just a claim that work
was delegated. hf2q answers four requests at the same time here; more wait
their turn. omp includes web search and URL reading; no separate
search-stack setup is needed.

Next time, run the serve command in step 2, then `omp` in another terminal.
Stop the server with **Ctrl-C** in terminal 1.

## If something stops you

- **Cannot connect:** check terminal 1. The guide uses `127.0.0.1:8081`
  throughout; don't start a second model server.
- **Command not found:** run `export PATH="$HOME/.local/bin:$PATH"` in that
  terminal.
- **Serving another model or context limit now:** run `omp models refresh`, then
  pick the model with `/model`.
- **Memory pressure:** shorten conversations or choose a smaller model.
  Four full-context conversations are not a hardware-independent guarantee.

For advanced serving controls, see [setup](setup.md) and
[GCD / GLP](gcd-in-hf2q.md).
