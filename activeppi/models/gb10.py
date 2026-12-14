"""Deploy and call the ActivePPI vision model over the configured SSH alias."""

import argparse
import base64
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
import tomllib

from activeppi.paths import ROOT


class GB10:
    def __init__(self, config: Path):
        with config.open("rb") as stream:
            settings = tomllib.load(stream)["gb10"]
        self.host = settings["host"]
        self.port = settings["port"]
        self.model = settings["model"]
        self.revision = settings["revision"]
        self.weight_source = settings.get("weight_source", "huggingface")
        if not isinstance(self.host, str) or not re.fullmatch(r"[\w][\w.-]*", self.host):
            raise ValueError("gb10.host must be an SSH alias or hostname")
        if type(self.port) is not int or not 1024 <= self.port <= 65535:
            raise ValueError("gb10.port must be an integer from 1024 to 65535")
        if not isinstance(self.model, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.model):
            raise ValueError("gb10.model must be a Hugging Face model ID")
        if not self.model.startswith("Qwen/Qwen"):
            raise ValueError("Only locally deployed Qwen models are supported")
        if not isinstance(self.revision, str) or not re.fullmatch(r"[a-f0-9]{40}", self.revision):
            raise ValueError("gb10.revision must be a 40-character model commit ID")
        if self.weight_source not in ("huggingface", "modelscope"):
            raise ValueError("gb10.weight_source must be huggingface or modelscope")

    def ssh(self, *command):
        return [
            "ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
            self.host, shlex.join(command),
        ]

    def deploy(self):
        downloader = (ROOT / "scripts/download_gb10_model.py").read_text(encoding="utf-8")
        installer = (ROOT / "scripts/install_gb10.sh").read_text(encoding="utf-8")
        pipeline = 'set -e\npython3 -c "$1" "$2" "$3" "$4"\nbash -c "$5" activeppi-vllm "$6" "$2" "$3"'
        command = self.ssh(
            "systemd-run", "--user", "--unit=activeppi-qwen4-deploy", "--collect",
            "--expand-environment=no", "--description=Deploy ActivePPI Qwen4 FP8", "bash", "-c", pipeline,
            "activeppi-deploy", downloader, self.model, self.revision, self.weight_source,
            installer, str(self.port),
        )
        result = subprocess.run(command, check=False)
        if result.returncode:
            raise RuntimeError(f"{self.host}: failed to start the deployment job (exit {result.returncode})")

    def api(self, path, payload=None, timeout=15):
        command = ["curl", "--silent", "--show-error", "--fail-with-body", "--noproxy", "*",
                   "--max-time", str(timeout), f"http://127.0.0.1:{self.port}/{path}"]
        body = None
        if payload is not None:
            command.extend(["--header", "Content-Type: application/json", "--data-binary", "@-"])
            body = json.dumps(payload)
        result = subprocess.run(self.ssh(*command), input=body or "", encoding="utf-8",
                                capture_output=True, timeout=timeout + 20)
        if result.returncode:
            detail = (result.stderr + result.stdout).strip()
            raise RuntimeError(f"{self.host} /{path} failed: {detail}")
        return json.loads(result.stdout)

    def status(self):
        return {
            "host": self.host,
            "version": self.api("version")["version"],
            "models": [item["id"] for item in self.api("v1/models")["data"]],
        }

    def structured_vision(self, image: bytes, prompt: str, name: str, schema: dict, *, max_tokens=256):
        """Make one image-grounded, schema-constrained call to the deployed model."""
        if image.startswith(b"\x89PNG\r\n\x1a\n"):
            media_type = "image/png"
        elif image.startswith(b"\xff\xd8\xff"):
            media_type = "image/jpeg"
        else:
            raise ValueError("an observation image in PNG or JPEG format is required")
        image_url = f"data:{media_type};base64,{base64.b64encode(image).decode('ascii')}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ]}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            },
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        start = time.perf_counter()
        response = self.api("v1/chat/completions", payload, timeout=120)
        wall_seconds = time.perf_counter() - start
        choice, = response["choices"]
        if choice["finish_reason"] != "stop":
            raise RuntimeError(f"model did not finish its response: {choice['finish_reason']}")
        decision = json.loads(choice["message"]["content"])
        return decision, response, wall_seconds

    def choose_action(self, image: bytes, scene: dict, actions: dict[str, str]):
        """Return a validated action proposal and measured inference times."""
        if not isinstance(scene, dict):
            raise ValueError("scene must be a JSON object")
        if not isinstance(actions, dict) or not actions or any(
            not isinstance(name, str) or not name.strip()
            or not isinstance(description, str) or not description.strip()
            for name, description in actions.items()
        ):
            raise ValueError("actions must map action names to nonempty descriptions")

        schema = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": list(actions)},
                "evidence_needed": {"type": "string"},
            },
            "required": ["action", "evidence_needed"],
            "additionalProperties": False,
        }
        prompt = (
            "Choose the next action for inspecting the requested simulation asset. Use both the image "
            "and the recorded scene evidence. Choose one of the provided actions that best "
            "addresses the remaining evidence gap. Only choose to finish if the required "
            "evidence is complete. Distinguish visible observations from measured values. "
            "In evidence_needed, briefly state the gap addressed or why the evidence is "
            "sufficient. Return one JSON object.\n"
            + json.dumps({"scene": scene, "actions": actions}, ensure_ascii=False)
        )
        decision, response, wall_seconds = self.structured_vision(image, prompt, "action_decision", schema)
        if (
            not isinstance(decision, dict)
            or set(decision) != {"action", "evidence_needed"}
            or not isinstance(decision["action"], str)
            or decision["action"] not in actions
            or not isinstance(decision["evidence_needed"], str)
            or not decision["evidence_needed"].strip()
        ):
            raise ValueError("model decision did not match the action schema")

        return {
            "host": self.host,
            "model": response["model"],
            "revision": self.revision,
            "decision": decision,
            "latency_s": {"client_wall": round(wall_seconds, 3)},
            "usage": response["usage"],
        }


class LocalQwen(GB10):
    effort = 'high'

    def structured_vision(self, *args, **kwargs):
        try:
            return super().structured_vision(*args, **kwargs)
        except RuntimeError as exc:
            if 'response: length' not in str(exc) or self.effort=='none':
                raise
        previous = self.effort
        try:
            self.effort = 'none'
            return super().structured_vision(*args, **kwargs)
        finally:
            self.effort = previous

    def api(self,path,payload=None,timeout=15):
        if payload:
            payload['reasoning_effort']=self.effort
        return super().api(path,payload,timeout=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/gb10.toml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("deploy", help="download the configured model and start the vLLM service")
    commands.add_parser("status", help="show the server version and models")
    infer = commands.add_parser("infer", help="choose an action from an image and scene JSON")
    infer.add_argument("image", type=Path)
    infer.add_argument("scenario", type=Path, help="JSON with scene and actions objects")
    args = parser.parse_args()
    try:
        client = GB10(args.config)
        if args.command == "deploy":
            client.deploy()
        elif args.command == "status":
            print(json.dumps(client.status(), ensure_ascii=False, indent=2))
        else:
            scenario = json.loads(args.scenario.read_text(encoding="utf-8"))
            result = client.choose_action(args.image.read_bytes(), scenario["scene"], scenario["actions"])
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (KeyError, OSError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"GB10: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
