#!/usr/bin/env python3
"""TRIAL, never for main. Tokens per second for draft widths, on text of this repository.

usage: inkling_width.py HF2Q_BINARY MODEL.gguf [PORT] [CHARACTERS]
Runs one agent with 0, 2, 3, 5 and 7 guesses, then four agents with 0 and 1.
CHARACTERS is the length of each agent's text; 200000 is about 60K tokens.
"""
import hashlib, http.client, json, os, signal, subprocess, sys, tempfile, threading, time

binary, model = sys.argv[1:3]
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8099
size = int(sys.argv[4]) if len(sys.argv) > 4 else 24000
root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# Always the files of one commit, so that trials of different heads compare.
git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, check=True).stdout.decode()
fixed = "2447a8098"
read = lambda p: git("show", f"{fixed}:{p}")
starts = ["src/serve/api/inkling/native/schedule.rs", "docs/ARCHITECTURE.md", "README.md", "docs/arch-onboarding.md"]
adrs = [f for f in git("ls-tree", "--name-only", fixed, "docs/adr/").splitlines() if "/ADR-" in f and f.endswith(".md")]
more = "\n\n".join(read(p) for p in adrs)
source = [(read(p) + "\n\n" + more[k * len(more) // 4:] + more)[:size] for k, p in enumerate(starts)]
tasks = ["Review this text and list what it does, step by step.", "Rewrite the first 60 lines with clearer names. Output only the result.",
         "Explain the three most important rules in this text.", "Write a short test plan for what this text describes."]


def ask(agent, task):
    body = dict(model=name, temperature=0, max_tokens=400, stream=True, stream_options=dict(include_usage=True), messages=[
        dict(role="system", content=f"You are agent {agent}."), dict(role="user", content=source[agent] + "\n\n" + tasks[task])])
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    first, text, out = None, "", 0
    for line in c.getresponse():
        if not line.startswith(b"data: {"):
            continue
        d = json.loads(line[6:])
        out = (d.get("usage") or {}).get("completion_tokens", out)
        for choice in d.get("choices", []):
            delta = choice.get("delta", {})
            piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
            if piece:
                first = first or time.time()
                text += piece
    return out, time.time() - (first or time.time()), hashlib.md5(text.encode()).hexdigest()[:8]


texts = {}
for agents, width in ((1, 0), (1, 2), (1, 3), (1, 5), (1, 7), (4, 0), (4, 1)):
    env = dict(os.environ, HF2Q_UNSAFE_EXPERIMENTS="1", INK_WIDTH=f"{width} {width}")
    log = tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
    server = subprocess.Popen([binary, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(port), "--state-root", tempfile.mkdtemp(), "--log-level", "info"], stdout=log, stderr=log, env=env)
    try:
        while True:
            if server.poll() is not None:
                sys.exit("server stopped: " + open(log.name).read()[-800:])
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                c.request("GET", "/v1/models")
                name = json.load(c.getresponse())["data"][0]["id"]
                break
            except OSError:
                time.sleep(0.5)
        for a in range(agents):
            ask(a, 3)  # reads each text once, so that the turns below begin together
        rows, begin = [], time.time()

        def agent(k):
            for task in range(3):
                rows.append((k, task, *ask(k, task)))

        threads = [threading.Thread(target=agent, args=(k,)) for k in range(agents)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        whole = time.time() - begin
        same = all(texts.setdefault((k, t), h) == h for k, t, _, _, h in rows)
        tokens, writing = sum(r[2] for r in rows), sum(r[3] for r in rows)
        drafts = [l.split("draft ")[1].strip() for l in open(log.name) if "Inkling draft accepted" in l][-len(rows):]
        print(f"agents {agents} guesses {width}: {tokens} tokens, {tokens / writing:.1f} tok/s per agent while writing, all done in {whole:.1f} s, texts equal to the runs before: {same}", drafts, flush=True)
    finally:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
