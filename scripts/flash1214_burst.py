#!/usr/bin/env python3
"""Send bursts of long prompts to a running hf2q server; print first-token times.

  hf2q serve ... &
  scripts/flash1214_burst.py --seed 1 mixed

one       one prompt (18K opening + 2K ending)
shared    four agents, the same opening, different endings, within 1 s
distinct  four agents, nothing in common, within 1 s
alone     a 60K prompt while --running N agents write
mixed     the same 60K prompt, interrupted by --shorts N short prompts, one
          after another, of --short-tokens N each

The same seed always gives the same prompts. For a before/after comparison,
restart the server between runs and use the same seed: `text` is a digest of
each greedy reply and must not change. On a server that is still up, use a new
seed, or the prompts will already be cached. `alone` and `mixed` read the
same prompt, so each needs its own fresh server.
"""
import argparse
import hashlib
import json
import random
import threading
import time
import urllib.request

WORDS = """time year people way day man thing woman life child world school state
family student group country problem hand part place case week company system
program question work government number night point home water room mother area
money story fact month lot right study book eye job word business issue side
kind head house service friend father power hour game line end member law car
city community name president team minute idea body information back parent face
others level office door health person art war history party result change
morning reason research girl guy moment air teacher force education""".split()


def words(seed, count):
    rng = random.Random(seed)
    return " ".join(rng.choice(WORDS) for _ in range(count))


class Call(threading.Thread):
    """One streamed chat request."""

    def __init__(self, args, name, system, user, reply=48):
        super().__init__(daemon=True)
        self.args, self.label = args, name
        self.body = {
            "model": args.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "max_tokens": reply,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        self.times, self.text, self.usage, self.error = [], "", {}, None
        self.first = threading.Event()

    def run(self):
        self.sent = time.monotonic()
        try:
            request = urllib.request.Request(
                self.args.url + "/v1/chat/completions",
                json.dumps(self.body).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(request, timeout=300) as reply:
                for line in reply:
                    if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                        continue
                    event = json.loads(line[6:])
                    if event.get("error"):
                        raise RuntimeError(event["error"])
                    self.usage = event.get("usage") or self.usage
                    for choice in event.get("choices", []):
                        delta = choice.get("delta", {})
                        text = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                        if text:
                            self.text += text
                            self.times.append(time.monotonic())
                            self.first.set()
            if not self.times or not self.usage:
                raise RuntimeError("the reply stopped early")
        except Exception as error:  # reported by the main thread
            self.error = error
        self.first.set()

    def ttft(self):
        return self.times[0] - self.sent

    def report(self):
        if self.error:
            raise SystemExit(f"{self.label}: {self.error}")
        cached = (self.usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        digest = hashlib.sha256(self.text.encode()).hexdigest()[:12]
        print(f"  {self.label:<10} first token {self.ttft():6.2f} s  "
              f"prompt {self.usage.get('prompt_tokens')}  cached {cached}  text {digest}")


def burst(args, title, calls):
    print(title)
    for call in calls:
        call.start()
        time.sleep(args.stagger)
    for call in calls:
        call.join()
    for call in calls:
        call.report()
    start = calls[0].sent
    print(f"  last first token {max(c.times[0] for c in calls) - start:.2f} s after the first request")


def agent(args, name, opening, ending):
    return Call(args, name, words(f"{args.seed}-{opening}", 18000),
                words(f"{args.seed}-{ending}", 2000) + "\n\nWhich word above is the most common?")


def worst_gap(runner, start, end):
    """The longest silence that overlaps the interval, even if it is all of it."""
    while runner.is_alive() and runner.times[-1] <= end:
        time.sleep(0.01)
    times = list(runner.times)
    if runner.error or times[-1] <= end:
        raise SystemExit(f"{runner.label} stopped before the long prompt was read: {runner.error}")
    return max(b - a for a, b in zip(times, times[1:]) if b > start and a < end)


def reading(args, runners, shorts):
    """Read one 60K prompt; print it, the shorts and the runners' worst gap."""
    long = Call(args, "long", "Answer briefly.",
                words(f"{args.seed}-long", 60000) + "\n\nWhich word above is the most common?")
    long.start()
    done = []
    if shorts:
        time.sleep(3)
    for i in range(shorts):
        short = Call(args, f"short {i + 1}", "Answer briefly.",
                     words(f"{args.seed}-long-short-{i}", args.short_tokens)
                     + "\n\nName one word from above.", reply=16)
        short.start()
        short.join()
        done.append(short)
    long.join()
    for call in [long, *done]:
        call.report()
    if (long.usage.get("prompt_tokens_details") or {}).get("cached_tokens"):
        raise SystemExit("the long prompt was already cached: restart the server")
    if runners:
        gap = max(worst_gap(runner, long.sent, long.times[0]) for runner in runners)
        print(f"  worst gap in a running agent {gap * 1000:.0f} ms")


def long_prompt(args, shorts):
    print(f"60K prompt, {args.running} running agents, {shorts} short prompts")
    runners = [
        Call(args, f"runner {i + 1}", "You are a novelist.",
             f"Write chapter {i + 1} of a very long novel. Do not stop early.", reply=12000)
        for i in range(args.running)
    ]
    for runner in runners:
        runner.start()
    for runner in runners:
        runner.first.wait()
    reading(args, runners, shorts)
    # Leaving ends the runners: they are daemon threads, so the server sees
    # their connections close.


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", nargs="+", choices=["one", "shared", "distinct", "alone", "mixed"])
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    parser.add_argument("--model", help="default: the first model the server lists")
    parser.add_argument("--seed", default="1")
    parser.add_argument("--stagger", type=float, default=0.25, help="seconds between arrivals")
    parser.add_argument("--running", type=int, default=2, choices=range(4))
    parser.add_argument("--shorts", type=int, default=1)
    parser.add_argument("--short-tokens", type=int, default=1500)
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if not args.model:
        with urllib.request.urlopen(args.url + "/v1/models", timeout=10) as reply:
            args.model = json.load(reply)["data"][0]["id"]
    for scenario in args.scenario:
        if scenario == "one":
            burst(args, "one 20K prompt", [agent(args, "agent 1", "one", "one-end")])
        elif scenario == "shared":
            burst(args, "four 20K prompts, shared 18K opening",
                  [agent(args, f"agent {i}", "shared", f"shared-end-{i}") for i in range(1, 5)])
        elif scenario == "distinct":
            burst(args, "four 20K prompts, distinct openings",
                  [agent(args, f"agent {i}", f"own-{i}", f"own-end-{i}") for i in range(1, 5)])
        else:
            long_prompt(args, args.shorts if scenario == "mixed" else 0)


if __name__ == "__main__":
    main()
