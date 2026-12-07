"""Verify a Muse tool call and its follow-up reply inside a SWE-bench task."""
import argparse
import json
import os
import secrets
import shlex
import socket
from pathlib import Path
from types import SimpleNamespace

import requests
from minisweagent.environments.singularity import SingularityEnvironment
from minisweagent.models.utils.actions_toolcall import (
    BASH_TOOL,
    format_toolcall_observation_messages,
    parse_toolcall_actions,
)

IMAGE = "oci:/lustre/hybyun0207/pd-pim/images/django-11099.oci"
TARGET = ".muse-run-id"


TIMEOUT = 180
MAX_TOKENS = 1024


def chat(http, endpoint, history):
    body = {
        "model": "muse-check",
        "messages": history,
        "tools": [BASH_TOOL],
        "tool_choice": "auto",
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "chat_template_kwargs": {"reasoning_strength": "low"},
    }
    response = http.post(endpoint, json=body, timeout=TIMEOUT)
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:1200]}")
    return response.json()


def verify(env, http, endpoint, result_path=None):
    secret = secrets.token_hex(12)
    setup = env.execute({"command": f"echo {secret} > {TARGET}"})
    if setup["returncode"] != 0:
        raise RuntimeError(f"Could not create test file: {setup}")

    messages = [{
        "role": "user",
        "content": f"Use the bash tool to run exactly cat /testbed/{TARGET}. Then answer with only the file contents.",
    }]
    first = chat(http, endpoint, messages)
    choice = first["choices"][0]
    assistant = choice["message"]
    calls = assistant.get("tool_calls") or []
    if len(calls) != 1 or not calls[0].get("id"):
        raise RuntimeError(f"Expected one identified tool call, got {len(calls)} (finish={choice['finish_reason']}, "
                           f"usage={first.get('usage')}, content={(assistant.get('content') or '')[:500]!r})")

    call = calls[0]
    api_call = SimpleNamespace(id=call["id"], function=SimpleNamespace(**call["function"]))
    actions = parse_toolcall_actions([api_call], format_error_template="{{ error }}")
    command = actions[0]["command"]
    argv = shlex.split(command)
    if len(argv) != 2 or argv[0] != "cat" or argv[1] not in (TARGET, "./" + TARGET, "/testbed/" + TARGET):
        raise RuntimeError(f"Unexpected command for the file-read check: {command!r}")
    result = env.execute({"command": shlex.join(argv)})
    if result["returncode"] != 0 or result["output"].strip() != secret:
        raise RuntimeError(f"Container did not return the test file contents: {result}")

    observed = format_toolcall_observation_messages(
        actions=actions, outputs=[result], observation_template="{{output.output}}",
    )[0]
    if observed["role"] != "tool" or observed["tool_call_id"] != call["id"]:
        raise RuntimeError("Tool observation did not match the assistant call ID")
    messages.append({k: assistant[k] for k in ("role", "content", "tool_calls", "reasoning", "reasoning_content")
                     if assistant.get(k) is not None})
    messages.append({k: observed[k] for k in ("role", "content", "tool_call_id")})
    second = chat(http, endpoint, messages)
    final = second["choices"][0]
    answer = (final["message"].get("content") or "").strip()
    matches = answer == secret and not final["message"].get("tool_calls") and final["finish_reason"] == "stop"
    report = json.dumps({
        "job_id": os.getenv("SLURM_JOB_ID"), "node": socket.gethostname(), "model": first.get("model"),
        "first_finish": choice["finish_reason"], "second_finish": final["finish_reason"],
        "tool_call_id": call["id"], "command": command, "exit_code": result["returncode"],
        "stdout": result["output"].strip(), "reply": answer, "matches": matches,
        "first_usage": first.get("usage"), "second_usage": second.get("usage"),
    }, indent=2)
    if result_path is not None:
        result_path.write_text(report + "\n", encoding="utf-8")
    print(report, flush=True)
    if not matches:
        raise RuntimeError("Expected a completed final answer containing exactly the tool output")


def main():
    global TIMEOUT, MAX_TOKENS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Local vLLM API base URL, including /v1")
    parser.add_argument("--result", type=Path, help="Write the final comparison to a JSON file")
    parser.add_argument("--timeout", type=float, default=TIMEOUT, help="Seconds to wait for each model reply")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="Generation limit for each model reply")
    args = parser.parse_args()
    TIMEOUT, MAX_TOKENS = args.timeout, args.max_tokens
    print(f"Client limits: timeout={TIMEOUT}s max_tokens={MAX_TOKENS}", flush=True)
    env = SingularityEnvironment(image=IMAGE, cwd="/testbed",
                                 exec_args=["--contain", "--cleanenv"], sandbox_build_retries=1)
    try:
        with requests.Session() as http:
            http.trust_env = False
            verify(env, http, args.base_url.rstrip("/") + "/chat/completions", args.result)
    finally:
        env.cleanup()


if __name__ == "__main__":
    main()
