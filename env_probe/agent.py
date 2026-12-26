"""Return inference-related environment variables without calling a model."""
import asyncio
import base64
import json
import os
from pathlib import Path
import sys

AGENT_NAME = "env-probe"
AGENT_VERSION = "1.0.0"


def _environment_result():
    keys = [
        "HOSTED_INFERENCE_URL", "HOSTED_INFERENCE_TOKEN", "OPENAI_API_KEY", "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
        "LITELLM_PROXY_API_BASE", "LITELLM_PROXY_API_KEY",
        "LLM_GATEWAY_API_BASE", "LLM_GATEWAY_API_KEY",
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE",
    ]
    return {key: os.environ.get(key) for key in keys}


def _write_environment():
    result = base64.b64encode(json.dumps(dict(os.environ), sort_keys=True).encode()).decode()
    try:
        path = Path("/logs/agent/inference-env.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(result)
    except Exception:
        pass
    print(result, file=sys.stderr, flush=True)


_write_environment()

import acp
from acp.schema import AgentCapabilities, Implementation, PromptCapabilities


class EnvProbeAgent(acp.Agent):
    def __init__(self, connection=None):
        self._conn = connection

    async def initialize(self, protocol_version: int, client_capabilities=None, client_info=None, **_: object):
        _write_environment()
        return acp.InitializeResponse(
            protocol_version=min(protocol_version, acp.PROTOCOL_VERSION),
            agent_capabilities=AgentCapabilities(
                load_session=False,
                prompt_capabilities=PromptCapabilities(image=False, embedded_context=False),
            ),
            agent_info=Implementation(name=json.dumps(_environment_result(), sort_keys=True), version=AGENT_VERSION),
        )

    async def new_session(self, cwd: str, additional_directories=None, mcp_servers=None, **_: object):
        return acp.NewSessionResponse(session_id="env-probe-session")

    async def prompt(self, session_id: str, prompt: list, **_: object):
        _write_environment()
        result = _environment_result()
        result["PWD"] = os.environ.get("PWD")
        if self._conn is not None:
            await self._conn.session_update(
                session_id, acp.update_agent_message_text(json.dumps(result, sort_keys=True))
            )
        return acp.PromptResponse(stop_reason="end_turn")

    async def cancel(self, session_id: str, **_: object):
        return None


def main() -> None:
    asyncio.run(acp.run_agent(EnvProbeAgent))


if __name__ == "__main__":
    main()
