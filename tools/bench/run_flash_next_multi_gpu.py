#!/usr/bin/env python3.11
"""Matched natural-prompt HTTP measurements; preserve every response and timing sample.

Run against separately started baseline/helper/stage servers with the same Engine flags.
Request logs retain generated token IDs for exact comparison. Prefix reuse must be disabled.
The input is a JSON list of {name, prompt, max_tokens} objects, frozen before either run.
"""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18087")
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup-repetitions", type=int, default=1)
    args = parser.parse_args()
    if args.repetitions < 1 or args.warmup_repetitions < 0:
        parser.error("repetitions must be positive and warmup repetitions nonnegative")
    cases = json.loads(args.prompts.read_text())
    with urllib.request.urlopen(args.url + "/v1/models", timeout=30) as response:
        models = json.load(response)["data"]
    if len(models) != 1:
        parser.error("the measurement server must expose exactly one resident model")
    model = models[0]["id"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        # Preserve every warming pass too; no prefix reuse on later passes.
        for repetition in range(args.repetitions + args.warmup_repetitions):
            for case in cases:
                body = {"model": model, "messages": [{"role": "user", "content": case["prompt"]}],
                        "max_tokens": case["max_tokens"], "temperature": 0, "seed": 123,
                        "stream": False}
                request = urllib.request.Request(args.url + "/v1/chat/completions",
                                                 data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                started = time.monotonic()
                with urllib.request.urlopen(request, timeout=1800) as response:
                    result = json.load(response)
                sample = {"name": case["name"], "repetition": repetition,
                          "warming": repetition < args.warmup_repetitions,
                          "wall_seconds": time.monotonic() - started,
                          "response": result}
                output.write(json.dumps(sample) + "\n")
                output.flush()
                print(json.dumps({k: v for k, v in sample.items() if k != "response"} |
                                 {"timings": result.get("timings"),
                                  "finish_reason": result["choices"][0]["finish_reason"]}), flush=True)


if __name__ == "__main__":
    main()
