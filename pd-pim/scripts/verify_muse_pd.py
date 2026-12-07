"""Check that a fresh Muse decode server actually consumes the prefill server's KV."""
import argparse
import json
import os
import time
from pathlib import Path

import requests
from prometheus_client.parser import text_string_to_metric_families


TIMEOUT = 180


def post(http, port, route, body):
    response = http.post(f"http://127.0.0.1:{port}/{route}", json=body, timeout=TIMEOUT)
    if not response.ok:
        raise RuntimeError(f"{route} on {port}: HTTP {response.status_code}: {response.text[:1200]}")
    return response.json()


def transfer_metrics(http, port):
    response = http.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
    response.raise_for_status()
    tokens = size = 0
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name == "vllm:nixl_bytes_transferred_sum":
                size += int(sample.value)
            elif (sample.name == "vllm:prompt_tokens_by_source_total"
                  and sample.labels.get("source") == "external_kv_transfer"):
                tokens += int(sample.value)
    return tokens, size


def verify(http, args, report):
    before_tokens, before_bytes = transfer_metrics(http, args.decode_port)
    text = "Inspect the repository and run its unit tests. " * 20
    tokens = post(http, args.prefill_port, "tokenize", {"model": "muse-pd", "prompt": text})["tokens"][:65]
    if len(tokens) != 65:
        raise RuntimeError("Expected a 65-token test prompt")
    options = dict(model="muse-pd", temperature=0, return_token_ids=True, ignore_eos=True,
                   add_special_tokens=False)
    p = post(http, args.prefill_port, "v1/completions", dict(
        options, prompt=tokens, max_tokens=1, kv_transfer_params={"do_remote_decode": True},
    ))
    first = p["choices"][0]["token_ids"]
    if p["choices"][0]["prompt_token_ids"] != tokens or len(first) != 1:
        raise RuntimeError("Prefill response token IDs do not match the requested handoff")
    handoff = p.get("kv_transfer_params") or {}
    if not (handoff.get("do_remote_prefill") and handoff.get("remote_engine_id")
            and any(handoff.get("remote_block_ids") or [])):
        raise RuntimeError(f"Prefill returned incomplete NIXL handoff metadata: {handoff}")
    report.update(prefill_prompt_tokens=len(tokens), prefill_first_token_ids=first, handoff=handoff)
    # NIXL pulls the KV for the original prompt. Decode samples its own first token.
    d = post(http, args.decode_port, "v1/completions", dict(
        options, prompt=tokens, max_tokens=8, kv_transfer_params=handoff,
    ))
    choice = d["choices"][0]
    deadline = time.monotonic() + 15
    while True:
        current_tokens, current_bytes = transfer_metrics(http, args.decode_port)
        transferred = current_tokens - before_tokens
        size = current_bytes - before_bytes
        if (transferred > 0 and size > 0) or time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    report.update(decode_external_tokens=transferred, nixl_bytes_transferred=size, decode_token_ids=choice["token_ids"],
                  decode_text=choice["text"])
    if not (transferred > 0 and size > 0 and choice["prompt_token_ids"] == tokens and len(choice["token_ids"]) == 8):
        raise RuntimeError("Expected external KV hits, positive NIXL transfer bytes and 8 decode output tokens")


def main():
    global TIMEOUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefill_port", type=int)
    parser.add_argument("decode_port", type=int)
    parser.add_argument("result", type=Path)
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="Seconds to wait for each server reply")
    args = parser.parse_args()
    TIMEOUT = args.timeout
    print(f"Client limits: timeout={TIMEOUT}s", flush=True)
    report = dict(job_id=os.getenv("SLURM_JOB_ID"), connector="NixlConnector", backend="UCX", passed=False)
    try:
        with requests.Session() as http:
            http.trust_env = False
            verify(http, args, report)
        report["passed"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        output = json.dumps(report, indent=2)
        args.result.write_text(output + "\n", encoding="utf-8")
        print(output, flush=True)


if __name__ == "__main__":
    main()
