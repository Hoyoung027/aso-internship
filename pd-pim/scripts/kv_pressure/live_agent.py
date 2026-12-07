"""Run one live SWE-bench agent session and correlate chat and tool events with vLLM."""
import json
import time
from types import SimpleNamespace

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.singularity import SingularityEnvironment
from minisweagent.exceptions import LimitsExceeded
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions

MAX_TOKENS = 1024
# Count the exact prompt only when the previous call left less than this much room.
# A single step rarely appends more; vLLM's own length error remains the fallback.
TOKENIZE_MARGIN = 32768
CONTEXT_ERROR = "maximum context length"


class LiveModel(LitellmModel):
    def __init__(self, http, ports, session, event, max_model_len, **config):
        super().__init__(**config)
        self.http, self.ports, self.session, self.event = http, ports, session, event
        self.max_model_len = max_model_len
        self.times = []
        self.previous = []

    def context_exceeded(self, prompt_tokens, detail=""):
        """End the session normally: the next prompt plus its output budget no longer fits the context."""
        self.event("context_exceeded", call=self.call, prompt_tokens=prompt_tokens, max_tokens=MAX_TOKENS,
                   max_model_len=self.max_model_len, detail=detail[:500])
        raise LimitsExceeded({"role": "exit", "content": "ContextExceeded",
                              "extra": {"exit_status": "ContextExceeded", "submission": ""}})

    def check(self, response):
        if response.status_code == 400 and CONTEXT_ERROR in response.text:
            self.context_exceeded(None, response.text)
        response.raise_for_status()

    def query(self, messages):
        self.call = f"kvp-s{self.session:03d}-t{len(self.times):03d}"
        body = dict(model="muse-pressure", messages=self._prepare_messages_for_api(messages),
                    tools=[BASH_TOOL], tool_choice="auto", temperature=0, max_tokens=MAX_TOKENS,
                    return_token_ids=True, include_reasoning=True, chat_template_kwargs={"reasoning_strength": "low"})
        port, prefill = self.ports
        if len(self.previous) + MAX_TOKENS + TOKENIZE_MARGIN > self.max_model_len:
            # Same limit in both modes. PD prefill uses max_tokens=1, so without this check it would
            # accept a prompt that decode then rejects, leaving the handed-off KV pinned on prefill.
            counted = self.http.post(f"http://127.0.0.1:{prefill or port}/tokenize", timeout=600, json=dict(
                model=body["model"], messages=body["messages"], tools=body["tools"],
                chat_template_kwargs=body["chat_template_kwargs"], add_generation_prompt=True))
            counted.raise_for_status()
            if counted.json()["count"] + MAX_TOKENS > self.max_model_len:
                self.context_exceeded(counted.json()["count"])
        self.event("request", call=self.call)
        start = time.monotonic()
        if prefill:
            url = f"http://127.0.0.1:{prefill}/v1/chat/completions"
            pre = self.http.post(url, json=dict(body, request_id=self.call+"-p", max_tokens=1,
                                                kv_transfer_params={"do_remote_decode": True}), timeout=600)
            self.check(pre)
            transfer = pre.json().get("kv_transfer_params") or {}
            if not transfer.get("do_remote_prefill") or not any(transfer.get("remote_block_ids") or []):
                raise RuntimeError(f"{self.call}: missing NIXL handoff")
            body["kv_transfer_params"] = transfer
            self.event("handoff", call=self.call, remote_request_id=transfer.get("remote_request_id"))
        body.update(request_id=self.call+"-d", stream=True, stream_options={"include_usage": True})
        content, reasoning, tools = [], [], {}
        prompt, output, usage, finish, ttft = [], [], None, None, None
        with self.http.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body,
                            stream=True, timeout=600) as response:
            self.check(response)
            for raw in response.iter_lines(chunk_size=512):
                if raw == b"data: [DONE]":
                    break
                if not raw.startswith(b"data: "):
                    continue
                part = json.loads(raw[6:])
                if "error" in part:
                    raise RuntimeError(str(part["error"]))
                prompt = part.get("prompt_token_ids") or prompt
                usage = part.get("usage") or usage
                for choice in part.get("choices", []):
                    ids = choice.get("token_ids") or []
                    if ids:
                        if ttft is None:
                            ttft = time.monotonic() - start
                        output.extend(ids)
                        self.event("tokens", call=self.call, count=len(ids))
                    delta = choice["delta"]
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                    for piece in delta.get("tool_calls") or []:
                        tool = tools.setdefault(piece["index"], dict(id="", type="function", function=dict(name="", arguments="")))
                        tool["id"] += piece.get("id") or ""
                        for field in ("arguments", "name"):
                            tool["function"][field] += (piece.get("function") or {}).get(field) or ""
                    finish = choice.get("finish_reason") or finish
            else:
                raise RuntimeError(f"{self.call}: stream ended before DONE")
        if not finish or ttft is None or not usage or not prompt:
            raise RuntimeError(f"{self.call}: missing token IDs, usage or finish reason")
        common = next((i for i, (a, b) in enumerate(zip(self.previous, prompt)) if a != b),
                      min(len(self.previous), len(prompt)))
        self.previous = prompt + output
        self.times.append(ttft)
        self.event("response", call=self.call, usage=usage, ttft_s=ttft, common_prefix=common,
                   appended_tokens=len(prompt)-common, finish=finish)
        message = dict(role="assistant", content="".join(content), reasoning="".join(reasoning))
        calls = [tools[i] for i in sorted(tools)]
        if calls:
            message["tool_calls"] = calls
        actions = parse_toolcall_actions(
            [SimpleNamespace(id=c["id"], function=SimpleNamespace(**c["function"])) for c in calls],
            format_error_template=self.config.format_error_template, template_kwargs={"finish_reason": finish})
        return {**message, "extra": {"actions": actions}}


class LiveEnvironment(SingularityEnvironment):
    def execute(self, action, **kwargs):
        result = super().execute(action, **kwargs)
        self.model.event("tool_result", call=self.model.call, action=action, result=result)
        return result


class LiveAgent(DefaultAgent):
    def execute_actions(self, message):
        if not message.get("extra", {}).get("actions"):
            return super().execute_actions(message)
        self.model.event("tool_wait_start", call=self.model.call)
        try:
            return super().execute_actions(message)
        finally:
            self.model.event("tool_wait_end", call=self.model.call)
