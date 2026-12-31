"""Replay synthetic Gemma 4 prompts against a fresh, dedicated llama-server."""

import argparse
import json
import random
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--requests", type=int, default=512)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.requests < 1:
        parser.error("expected a valid port and a positive request count")

    def post(path, **body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)

    def measure(messages):
        prompt = post("apply-template", messages=messages)["prompt"]
        return len(post("tokenize", content=prompt, parse_special=True, add_special=False)["tokens"])

    rng = random.Random(408507)
    # Exclude BOS. The server restores just that token after the first prompt.
    lengths = (420, 404, 574, 443)
    for i in range(args.requests):
        n = lengths[i % len(lengths)]
        prefix = f"{rng.randrange(100000, 999999)} This is a short test. Repeat these colors in order:"
        messages = [{"role": "user", "content": prefix}]
        colors = [" red", " blue", " green", " orange", " yellow"]
        messages[0]["content"] += "".join(rng.choice(colors) for _ in range(n - measure(messages)))
        if measure(messages) != n:
            raise RuntimeError(f"request {i} could not reach {n} tokens with this template and tokenizer")
        result = post("v1/chat/completions", messages=messages, temperature=0, seed=42,
                      max_tokens=4, cache_prompt=True)
        total = result["usage"]["prompt_tokens"]
        evaluated = result["timings"]["prompt_n"]
        print(i, n, total, evaluated, repr(result["choices"][0]["message"]["content"]), flush=True)
        if total != n + 1 or evaluated != n + int(i == 0):
            raise RuntimeError(f"request {i} did not follow the expected single-token cache reuse pattern")


if __name__ == "__main__":
    main()
