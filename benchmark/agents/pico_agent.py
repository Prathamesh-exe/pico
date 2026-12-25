"""Harbor custom agent adapter for Pico.

Runs Pico headlessly inside the task container using the package wheel built from
this repository. Only `opencode-go/deepseek-v4.1-flash` (DeepSeek V4.1 Flash 1214)
is accepted.
"""

from __future__ import annotations

import json
import re
import shlex
import uuid
from pathlib import Path
from typing import override

from pydantic import Field

from harbor.agents.agent_auth_resolution import ModelConnectionSpec, ProviderAccess
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat

PICO_MODEL_ID = "deepseek-v4.1-flash"
PICO_MODEL_SLUG = "opencode-go/deepseek-v4.1-flash"
OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
REMOTE_VENV = "/tmp/pico-venv"
REMOTE_PYTHON = f"{REMOTE_VENV}/bin/python"
REMOTE_PICO = f"{REMOTE_VENV}/bin/pico"
REMOTE_RUNNER = "/tmp/pico_bench_runner.py"


class PicoAgentOptions(InstalledAgentOptions):
    max_steps: int = Field(
        default=30,
        ge=1,
        description="Maximum model calls per task for the Pico benchmark harness (matches Pico's default max_steps).",
    )
    wheel_path: str | None = Field(
        default=None,
        description="Host path to the Pico wheel. Defaults to benchmark/dist/pico_agent-*.whl.",
    )


class PicoAgent(BaseInstalledAgent):
    """Installed Harbor agent that runs this repository's Pico package."""

    options_model = PicoAgentOptions
    DEFAULT_SETUP_TIMEOUT_SEC = 900.0
    capabilities = AgentCapabilities(base_url=True)
    MODEL_CONNECTION = ModelConnectionSpec(
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENCODE_API_KEY"],
            base_url_candidate_names=["PICO_BASE_URL"],
        ),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
        default_api_format_by_provider={"default": ModelApiFormat.OPENAI_CHAT_COMPLETIONS},
        api_key_destination_names={"default": "OPENCODE_API_KEY"},
        base_url_destination_names={"default": "PICO_BASE_URL"},
    )

    @staticmethod
    @override
    def name() -> str:
        return "pico"

    @property
    def _pico_options(self) -> PicoAgentOptions:
        if isinstance(self.options, PicoAgentOptions):
            return self.options
        return PicoAgentOptions()

    @staticmethod
    def _default_wheel_path() -> Path:
        benchmark_dir = Path(__file__).resolve().parents[1]
        wheels = sorted((benchmark_dir / "dist").glob("pico_agent-*.whl"))
        if not wheels:
            raise FileNotFoundError(
                "Pico wheel not found. Build it with: uv build --wheel -o benchmark/dist"
            )
        return wheels[-1]

    def _wheel_path(self) -> Path:
        configured = self._pico_options.wheel_path
        if configured:
            return Path(configured).expanduser().resolve()
        return self._default_wheel_path()

    def _validate_model(self) -> None:
        if self.model_name != PICO_MODEL_SLUG:
            raise ValueError(
                f"Pico benchmark adapter only supports model {PICO_MODEL_SLUG!r}; "
                f"received {self.model_name!r}"
            )

    @override
    def get_version_command(self) -> str:
        return f"{shlex.quote(REMOTE_PICO)} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        match = re.search(r"(\d+\.\d+\.\d+)", stdout)
        if match is None:
            raise ValueError(f"Could not parse Pico version from {stdout!r}")
        return match.group(1)

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        self._validate_model()
        await self.ensure_system_dependencies(
            environment,
            ("python3", "python_pip", "python_venv", "coreutils", "ca_certificates"),
        )
        wheel = self._wheel_path()
        if not wheel.is_file():
            raise FileNotFoundError(f"Pico wheel not found: {wheel}")
        remote_wheel = f"/tmp/{wheel.name}"
        await environment.upload_file(wheel, remote_wheel)
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                f"rm -rf {shlex.quote(REMOTE_VENV)}; "
                f"python3 -m venv {shlex.quote(REMOTE_VENV)}; "
                f"{shlex.quote(REMOTE_PYTHON)} -m pip install --disable-pip-version-check "
                f"--no-cache-dir --quiet {shlex.quote(remote_wheel)}; "
                f"{shlex.quote(REMOTE_PICO)} --version"
            ),
            timeout_sec=600,
        )

    @override
    async def configure(self, environment: BaseEnvironment) -> None:
        self._validate_model()
        runner = Path(__file__).with_name("pico_runner.py")
        if not runner.is_file():
            raise FileNotFoundError(f"Pico benchmark runner not found: {runner}")
        await environment.upload_file(runner, REMOTE_RUNNER)

    @override
    def version(self) -> str | None:
        return self._version

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        self._validate_model()
        env = dict(self.model_connection.env)
        if not env.get("OPENCODE_API_KEY"):
            raise RuntimeError(
                "Pico requires OPENCODE_API_KEY. Set it in the host environment or pass "
                "--api-key-name OPENCODE_API_KEY."
            )
        options = self._pico_options
        base_url = (
            self.model_connection.execution_base_url or OPENCODE_GO_BASE_URL
        ).rstrip("/")
        env.update(
            {
                "PICO_BENCH_MODEL": PICO_MODEL_ID,
                "PICO_MODEL": PICO_MODEL_ID,
                "PICO_PROVIDER": "opencode-go",
                "PICO_BASE_URL": base_url,
                "PICO_MAX_STEPS": str(options.max_steps),
                "PICO_APPROVAL": "auto",
                "PYTHONUNBUFFERED": "1",
            }
        )

        logs_dir = self.environment_logs_dir.as_posix()
        trace_path = f"{logs_dir}/pico_trace.jsonl"
        summary_path = f"{logs_dir}/pico_summary.json"
        instruction_path = f"/tmp/pico-instruction-{uuid.uuid4().hex}.txt"
        await self._upload_config_text(
            environment,
            content=instruction,
            remote_path=instruction_path,
            filename="instruction.txt",
        )

        quoted_logs = shlex.quote(logs_dir)
        command = (
            f"mkdir -p {quoted_logs}; set +e; "
            f"{shlex.quote(REMOTE_PYTHON)} {shlex.quote(REMOTE_RUNNER)} "
            f"--instruction-file {shlex.quote(instruction_path)} "
            f"--trace {shlex.quote(trace_path)} "
            f"--summary {shlex.quote(summary_path)} "
            f"> {quoted_logs}/pico-runner.out 2> {quoted_logs}/pico-runner.err; "
            f"code=$?; printf '%s\\n' \"$code\" > {quoted_logs}/pico-runner.exit; exit $code"
        )
        await self.exec_as_agent(environment, command=command, env=env)

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        summary_path = self.logs_dir / "pico_summary.json"
        if not summary_path.is_file():
            return
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return

        def token_value(key: str) -> int | None:
            value = data.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) else None

        context.n_input_tokens = token_value("prompt_tokens")
        context.n_output_tokens = token_value("completion_tokens")
        metadata = dict(context.metadata or {})
        metadata["pico"] = {
            key: data.get(key)
            for key in (
                "status",
                "stop_reason",
                "steps",
                "elapsed_seconds",
                "tool_calls",
                "failed_tool_calls",
                "tool_calls_by_name",
                "failed_tool_calls_by_name",
                "response_models",
                "model",
                "provider",
                "base_url",
                "max_steps",
                "workspace",
                "error_type",
                "error",
                "hint",
            )
        }
        context.metadata = metadata
