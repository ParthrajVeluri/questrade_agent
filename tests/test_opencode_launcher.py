import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests

import agent
from config import Settings
from opencode import launcher
from tests.fakes import FakeResponse

SIGNED_OUT = "! questrade  needs authentication"
CONNECTED = "* questrade  connected"
LOCAL_MODELS = f"{launcher.MODEL_ID}\nollama/other:latest"


class ConfigTests(unittest.TestCase):
    def test_follows_the_settings(self):
        options = Settings.model_validate(
            {
                "model": {
                    "name": "other",
                    "base_url": "http://host:1/",
                    "context_tokens": 9000,
                    "max_output_tokens": 700,
                }
            }
        )
        provider = launcher.opencode_config(options)["providers"]["ollama"]
        self.assertEqual(provider["settings"]["baseURL"], "http://host:1/v1")
        (model,) = provider["models"].values()
        self.assertEqual(model["limit"], {"context": 9000, "output": 700})

    def test_denies_by_default_and_always_asks_before_an_order(self):
        rules = launcher.opencode_config()["permissions"]
        self.assertEqual((rules[0]["action"], rules[0]["effect"]), ("*", "deny"))
        self.assertEqual(
            (rules[-1]["action"], rules[-1]["effect"]), (launcher.ORDER_TOOL, "ask")
        )
        self.assertEqual(
            [(rule["action"], rule["effect"]) for rule in rules[1:-1]],
            [(tool, "allow") for tool in launcher.READ_TOOLS],
        )
        for tool in launcher.READ_TOOLS:
            # A wildcard would let in tools that do not fit or that change something.
            self.assertRegex(tool, r"^questrade_(get|list|search)_[a-z_]+$")

    def test_allows_only_the_local_model_and_no_shortcuts_for_approval(self):
        policies = {
            (item["action"], item["resource"]): item["effect"]
            for item in launcher.opencode_config()["policies"]
        }
        self.assertEqual(
            [key for key, effect in policies.items() if effect == "allow"],
            [("provider.use", "ollama")]
            + [("experimental.tool.auto", f"{tool}:*") for tool in launcher.READ_TOOLS],
        )
        self.assertNotIn(launcher.ORDER_TOOL, launcher.READ_TOOLS)
        for action in ("provider.use", "experimental.permission.save", "experimental.tool.auto"):
            self.assertEqual(policies[(action, "*")], "deny")

    def test_orders_are_the_only_write_access(self):
        writes = [
            scope
            for scope in launcher.SCOPES
            if scope not in {"openid", "offline_access"}
            and not scope.endswith((".read", ":read"))
        ]
        self.assertEqual(writes, ["mcp:brokerage.orders.all"])


class PrepareTests(unittest.TestCase):
    """Run the real preparation with a fake OpenCode program and a fake Ollama."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.statuses = [CONNECTED]
        self.models = LOCAL_MODELS
        self.service = json.dumps({"env": launcher.OFFLINE})
        self.commands = []
        self.environments = []
        self.now = 0.0
        options = Settings.model_validate({"opencode": {"directory": folder.name}})
        for patcher in (
            patch.object(launcher, "settings", options),
            patch.object(launcher.shutil, "which", lambda name: "/bin/opencode"),
            patch.object(launcher.subprocess, "run", self.run_command),
            patch.object(launcher.time, "monotonic", lambda: self.now),
            patch.object(launcher.time, "sleep", self.sleep),
            patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(launcher.requests, "post", return_value=FakeResponse())
        self.ollama = patcher.start()
        self.addCleanup(patcher.stop)

    def sleep(self, seconds):
        self.now += seconds

    def run_command(self, command, **options):
        arguments = " ".join(command[1:])
        self.commands.append(arguments)
        self.environments.append(options["env"])
        output = ""
        if arguments == "mcp list":
            output = self.statuses[0]
            if len(self.statuses) > 1:
                self.statuses.pop(0)
        elif arguments == "models":
            output = self.models
        elif arguments == "service get":
            output = self.service
        return subprocess.CompletedProcess(command, 0, output, "")

    def test_writes_the_settings_and_creates_the_model(self):
        launcher.prepare()
        written = json.loads((self.directory / "opencode.json").read_text())
        self.assertEqual(written, launcher.opencode_config())
        body = self.ollama.call_args.kwargs["json"]
        self.assertEqual(body["from"], Settings().model.name)
        self.assertEqual(body["parameters"]["num_ctx"], Settings().model.context_tokens)
        self.assertNotIn("mcp auth questrade", self.commands)

    def test_signs_in_only_when_needed(self):
        self.statuses = [SIGNED_OUT, CONNECTED]
        launcher.prepare()
        self.assertEqual(self.commands.count("mcp auth questrade"), 1)

    def test_unfinished_sign_in_stops_the_start(self):
        self.statuses = [SIGNED_OUT]
        with self.assertRaisesRegex(RuntimeError, "needs authentication"):
            launcher.prepare()

    def test_ignored_settings_stop_the_start(self):
        self.statuses = ["No MCP servers configured"]
        with self.assertRaisesRegex(RuntimeError, "did not accept its settings"):
            launcher.prepare()

    def test_other_models_stop_the_start(self):
        for models in (f"{LOCAL_MODELS}\nopencode/free", "ollama/other:latest", ""):
            with self.subTest(models=models):
                self.models = models
                with self.assertRaisesRegex(RuntimeError, "not limited to the local"):
                    launcher.prepare()

    def test_missing_program_and_ollama_are_explained(self):
        with (
            patch.object(launcher.shutil, "which", lambda name: None),
            self.assertRaisesRegex(RuntimeError, "npm install"),
        ):
            launcher.prepare()
        self.ollama.side_effect = requests.ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "Ollama"):
            launcher.prepare()

    def test_cloud_features_are_turned_off_in_a_running_service(self):
        self.service = "{}"
        launcher.prepare()
        self.assertIn("service restart", self.commands)
        for name in launcher.OFFLINE:
            self.assertIn(f"service set env {name} 1", self.commands)

    def test_api_tokens_are_not_passed_on(self):
        with patch.dict(os.environ, {"QUESTRADE_REFRESH_TOKEN": "secret"}):
            launcher.prepare()
        for environment in self.environments:
            self.assertNotIn("QUESTRADE_REFRESH_TOKEN", environment)


class StartTests(unittest.TestCase):
    def start(self, server, **voice):
        """Return which of the three chats `agent.main` opens."""
        options = Settings.model_validate({"mcp": {"server": server}, **voice})
        opened = []
        with (
            patch.object(agent, "settings", options),
            patch.object(agent, "_run_local", lambda: opened.append("local")),
            patch.object(agent, "TTS"),
            patch.object(agent, "_create_listener"),
            patch.object(launcher, "prepare"),
            patch.object(launcher, "open_screen", lambda: opened.append("screen")),
            patch("opencode.chat.opencode_session"),
            patch("opencode.chat.run_chat", lambda *_: opened.append("voice")),
            patch("builtins.print"),
        ):
            agent.main()
        return opened

    def test_each_setting_opens_the_right_chat(self):
        on = {"enabled": True}
        self.assertEqual(self.start("local"), ["local"])
        self.assertEqual(self.start("local", speech_to_text=on), ["local"])
        self.assertEqual(self.start("questrade"), ["screen"])
        self.assertEqual(self.start("questrade", speech_to_text=on), ["voice"])
        self.assertEqual(self.start("questrade", text_to_speech=on), ["voice"])


if __name__ == "__main__":
    unittest.main()
