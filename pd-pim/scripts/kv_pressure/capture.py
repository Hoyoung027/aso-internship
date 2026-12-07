"""Collect real model token IDs and tool waits in independent SWE-bench sandboxes."""
import argparse
import json
import time
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace

import requests
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.singularity import SingularityEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL, parse_toolcall_actions


class RecordingModel(LitellmModel):
    def __init__(self, port, **config):
        super().__init__(**config)
        self.port = port
        self.turns = []
        self.http = requests.Session()
        self.http.trust_env = False

    def query(self, messages):
        body = dict(model="muse-pressure", messages=self._prepare_messages_for_api(messages),
                    tools=[BASH_TOOL], tool_choice="auto", temperature=0, max_tokens=1024,
                    return_token_ids=True, include_reasoning=True, chat_template_kwargs={"reasoning_strength": "low"})
        response = self.http.post(f"http://127.0.0.1:{self.port}/v1/chat/completions", json=body, timeout=600)
        if not response.ok:
            raise RuntimeError(f"Chat HTTP {response.status_code}: {response.text[:1000]}")
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        prompt = data["prompt_token_ids"]
        output = choice["token_ids"]
        if not prompt or not output:
            raise ValueError("Server returned no token IDs")
        self.turns.append(dict(prompt=prompt, output=output, tools=[], response=message))
        calls = [SimpleNamespace(id=c["id"], function=SimpleNamespace(**c["function"]))
                 for c in message.get("tool_calls") or []]
        actions = parse_toolcall_actions(calls, format_error_template=self.config.format_error_template,
                                         template_kwargs={"finish_reason": choice["finish_reason"]})
        return {**message, "extra": {"actions": actions}}


class RecordingEnvironment(SingularityEnvironment):
    def __init__(self, model, **config):
        self.model = model
        super().__init__(**config)

    def execute(self, action, **kwargs):
        start = time.monotonic()
        log = dict(action=action, start_ns=time.time_ns())
        try:
            result = super().execute(action, **kwargs)
            log.update(result)
            return result
        finally:
            log.update(duration_s=time.monotonic() - start, end_ns=time.time_ns())
            self.model.turns[-1]["tools"].append(log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("port", type=int)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid capture shard")
    if args.steps < 2:
        parser.error("At least two turns are needed to observe a resumed session")
    root = args.directory
    cfg = yaml.safe_load(files("minisweagent").joinpath("config/benchmarks/swebench.yaml").read_text())
    target = root / f"traces-{args.steps}"
    target.mkdir(exist_ok=True)
    tasks = json.loads((root / "tasks.json").read_text())
    if not tasks or len({t["instance_id"] for t in tasks}) != len(tasks):
        raise ValueError("Run prepare.py to stage distinct tasks first")
    for task in tasks[args.shard::args.shards]:
        key = task["instance_id"]
        path = target / (key + ".json")
        if path.exists():
            continue
        model = RecordingModel(args.port, model_name="muse-pressure",
                               observation_template=cfg["model"]["observation_template"],
                               format_error_template=cfg["model"]["format_error_template"])
        env = RecordingEnvironment(model, image=task["local_image"], cwd="/testbed",
                                   exec_args=["--containall", "--cleanenv", "--no-mount", "cwd,bind-paths"],
                                   env=cfg["environment"]["env"], sandbox_build_retries=1)
        try:
            agent = DefaultAgent(model, env, **(cfg["agent"] | {"step_limit": args.steps, "cost_limit": 0}))
            info = agent.run(task["problem_statement"])
            if not any(t["tools"] for t in model.turns[:-1]):
                raise RuntimeError(f"{key}: no observed tool-to-model resumption ({info.get('exit_status')})")
            scratch = path.with_suffix(".tmp")
            scratch.write_text(json.dumps(dict(instance_id=key, turns=model.turns,
                                               image=task["image"], exit_status=info["exit_status"])))
            scratch.replace(path)
            print(key, len(model.turns), info["exit_status"], flush=True)
        finally:
            model.http.close()
            env.cleanup()


if __name__ == "__main__":
    main()
