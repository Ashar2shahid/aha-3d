"""Exercise the real Python ACP client against a local stdio peer."""

import json
import os
import subprocess
import sys
import time
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from PIL import Image

from aha3d import owned_process, runtime
from aha3d.cli import _check_agents
from aha3d.engine import acp_session
from aha3d.engine.budget import BudgetStop
from aha3d.engine.decision import STRING, DecisionError, OutputGuardError, Thread, strict_object
from aha3d.io import read
from aha3d.video_input import agent_geometry, coverage_conversation, source_inventory

SCHEMA = strict_object({"label": STRING})
AGENT = Path(__file__).parent / "fixtures/acp_agent.py"


class ACPTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.requests = self.root / "requests"
        self.ledger = self.root / "tokens.json"
        self.image = self.root / "evidence.jpg"
        Image.new("RGB", (8, 8), "gray").save(self.image)

    def config(self, scenario, budget=None):
        command = [sys.executable, str(AGENT), scenario, str(self.requests)]
        return dict(
            harness="test",
            runtime=dict(harnesses={"test": command}),
            token_budget=budget,
            _token_ledger=str(self.ledger),
        )

    def thread(self, scenario, *, directory=None, budget=None, **options):
        return Thread(
            self.root / (directory or scenario),
            config=self.config(scenario, budget),
            model="vision",
            effort="high",
            capacity_waits=(0, 0),
            **options,
        )

    def history(self):
        return [json.loads(line) for line in self.requests.read_text().splitlines()]

    def prompts(self):
        return [req["params"]["prompt"] for req in self.history() if req.get("method") == "session/prompt"]

    def test_actual_protocol_multimodal_stream_and_cache(self):
        with closing(self.thread("ok")) as thread:
            thread.enable_local_tools(self.root, "Inspect the room.")
            answer = thread.ask("first", "Identify.", SCHEMA, images=[self.image])
            self.assertEqual(answer, {"label": "chair"})
            self.assertTrue(coverage_conversation.large_history(thread, limit=700))
            self.assertEqual(thread.usage()["input_tokens"], 10)
            self.assertEqual(thread.usage()["uncached_input_tokens"], 8)
            attempt = thread.state["calls"][0]["attempts"][0]
            self.assertEqual(attempt["settings"]["thought_level"], "high")
            self.assertEqual(attempt["settings"]["model"], "vision")
            self.assertNotIn("excluded", Path(attempt["log"]).read_text())
            self.assertEqual(read(attempt["progress"])["status"], "completed")
            self.assertEqual(self.prompts()[0][1]["mimeType"], "image/jpeg")
            self.assertIn("JSON Schema", self.prompts()[0][0]["text"])
            with self.assertRaisesRegex(DecisionError, "producer is active"):
                self.thread("ok")
        before = self.history()
        with closing(self.thread("ok")) as reopened:
            self.assertEqual(reopened.ask("first", "Identify.", SCHEMA, images=[self.image]), answer)
            self.assertEqual(self.history(), before)

    def test_speed_only_changes_after_model_selection_and_explicit_request(self):
        for tier in ("default", "fast"):
            with closing(self.thread("ok", directory=tier)) as thread:
                thread.agent_config["runtime"]["service_tier"] = tier
                thread.ask("one", "Identify", SCHEMA)
                requests = [
                    r["params"] for r in self.history() if r.get("method") == "session/set_config_option"
                ]
                changes = [(r["configId"], r["value"]) for r in requests]
                if tier == "default":
                    self.assertNotIn(("fast-mode", "fast"), changes)
                else:
                    self.assertEqual(changes[-1], ("fast-mode", "fast"))
                    self.assertIn(("backend", "vision"), changes[:-1])

    def test_capability_probe_uses_one_session_and_no_prompts(self):
        rows, errors, warnings = [], [], []
        config = self.config("ok")
        roles = [("Geometry", dict(config, model="vision")), ("Workers", dict(config, model="other"))]
        _check_agents(roles, config["runtime"], True, rows, errors, warnings)
        self.assertEqual(len(errors), 1)
        self.assertIn("Workers", errors[0])
        self.assertIn("images=True", str(rows))
        self.assertEqual([req.get("method") for req in self.history()].count("session/new"), 1)
        self.assertFalse(self.prompts())

    def test_profile_separates_harnesses_and_redacts_private_ids(self):
        for name, role in [("private_a", "decisions"), ("private_b", "coverage_decisions/merge_00012")]:
            folder = self.root / "geometry" / role
            folder.mkdir(parents=True)
            usage = dict(total_tokens=12) if name == "private_a" else {}
            attempt = dict(usage=usage, usage_incomplete=not usage, completed=True)
            row = dict(
                harness=name,
                transport="acp",
                model="provider/private_model",
                calls=[dict(attempts=[attempt])],
            )
            (folder / "thread.json").write_text(json.dumps(row))
        (self.root / "minimum_result.json").write_text(json.dumps(dict(usage=dict(total_tokens=123))))
        script = Path(__file__).resolve().parents[1] / "tools/profile_run.py"
        subprocess.run([sys.executable, script, self.root], check=True)
        summary = read(self.root / "profile_summary.json")
        self.assertIsNone(summary["accounting"]["attempt_sum"]["total_tokens"])
        self.assertEqual(summary["accounting"]["minimum_result"]["total_tokens"], 123)
        self.assertEqual(summary["per_role"]["controller"]["harness_ids"], [1])
        self.assertEqual(summary["per_role"]["merge"]["harness_ids"], [2])
        self.assertNotIn("private_", json.dumps(summary) + (self.root / "PROFILE.md").read_text())

    def test_unrecognized_notification_is_logged_without_losing_the_turn(self):
        with closing(self.thread("extension")) as thread, self.assertNoLogs("acp.connection", level="ERROR"):
            self.assertEqual(thread.ask("one", "Test", SCHEMA)["label"], "chair")
            self.assertIn("quota/status_update", (thread.directory / "agent.stderr.log").read_text())

    def test_restore_or_rebuild_context(self):
        for scenario in ("load", "resume", "lost", "fresh"):
            with self.subTest(scenario=scenario):
                with closing(self.thread(scenario)) as first:
                    first.ask("start", "First", SCHEMA)
                with closing(self.thread(scenario)) as second:
                    self.assertEqual(second.reconnect(), scenario in ("lost", "fresh"))
                    second.ask("follow", "Follow up", SCHEMA)
                    text = self.prompts()[-1][0]["text"]
                    if scenario in ("lost", "fresh"):
                        self.assertNotEqual(first.thread_id, second.thread_id)
                        self.assertIn("prior_answer", text)
                    else:
                        self.assertEqual(first.thread_id, second.thread_id)
                        self.assertNotIn("prior_answer", text)
                        self.assertIn("session/" + scenario, [r.get("method") for r in self.history()])

    def test_replacement_reopens_evidence_for_the_active_revision(self):
        state = dict(
            active_candidate="verified",
            display_queue=[dict(receipt="partial", remaining=["third"])],
            delivered_receipts={
                "partial": dict(images=["first", "second"], render_candidate="verified"),
                "review": dict(images=["fourth"], render_candidate="verified"),
                "obsolete": dict(images=["old"], render_candidate="superseded"),
            },
            source_inventory_delivered={"revision": 1},
            workflow_context_delivered={"conversation": "old"},
        )
        coverage_conversation.redeliver(state)
        self.assertEqual(
            state["display_queue"],
            [
                dict(receipt="partial", remaining=["first", "second", "third"]),
                dict(receipt="review", remaining=["fourth"]),
            ],
        )
        self.assertEqual(state["delivered_receipts"], {})
        self.assertNotIn("source_inventory_delivered", state)
        self.assertNotIn("workflow_context_delivered", state)

    def test_rejects_text_only_harness_without_prompt(self):
        with (
            closing(self.thread("text", budget=20)) as thread,
            self.assertRaisesRegex(DecisionError, "image prompts"),
        ):
            thread.ask("first", "Identify", SCHEMA, images=[self.image])
        self.assertEqual(self.prompts(), [])
        self.assertEqual(read(self.ledger), {"limit": 20, "spent": 0})
        with closing(self.thread("ok", budget=20)) as thread:
            self.assertEqual(thread.ask("one", "Test", SCHEMA)["label"], "chair")

    def test_inventory_stops_on_auth_or_permission_denial(self):
        for scenario, status in [("auth", "authentication_required"), ("escape", "permission_denied")]:
            state = dict(decision_prefix="scene")
            with self.subTest(scenario=scenario), closing(self.thread(scenario)) as thread:
                with self.assertRaises(DecisionError) as failure:
                    source_inventory.prepare(thread, state, self.root, {}, [str(self.image)], "vision")
                self.assertEqual(failure.exception.resource_stop, status)
                self.assertEqual(read(thread.path)["calls"][0]["status"], status)
                self.assertNotIn("source_inventory", state)
        self.assertEqual(len(self.prompts()), 1)

    def test_termination_cancels_the_session_and_reaps_the_adapter(self):
        program = """
import json, sys
from contextlib import closing
from aha3d.engine.decision import Thread, STRING, strict_object
from aha3d.owned_process import ProcessInterrupted
try:
    with closing(Thread(sys.argv[1], config=json.loads(sys.argv[2]), model=None)) as thread:
        thread.ask("one", "Test", strict_object({"label": STRING}))
except ProcessInterrupted:
    sys.exit(130)
"""
        folder = self.root / "terminate"
        command = [sys.executable, "-c", program, str(folder), json.dumps(self.config("wait"))]
        with subprocess.Popen(command) as producer:
            try:
                deadline = time.monotonic() + 20
                while not self.requests.exists() or "session/prompt" not in self.requests.read_text():
                    self.assertIsNone(producer.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(0.05)
                producer.terminate()
                self.assertEqual(producer.wait(timeout=8), 130)
            finally:
                if producer.poll() is None:
                    producer.kill()
        state = read(folder / "thread.json")
        self.assertEqual(state["calls"][0]["status"], "cancelled")
        self.assertEqual(self.history()[-1]["method"], "session/cancel")
        # The test adapter uses its PID as the session ID.
        with self.assertRaises(ProcessLookupError):
            os.kill(int(state["thread"]), 0)

    def test_inventory_denial_cancels_concurrent_shell_preparation(self):
        started = Event()

        def shell(*args):
            started.set()
            self.assertTrue(owned_process.cancel_event.get().wait(5))
            raise CancelledError()

        def inventory():
            self.assertTrue(started.wait(5))
            raise acp_session.PermissionDenied("Declined")

        with patch.object(agent_geometry.agent_policy, "prepare_shell", side_effect=shell):
            with self.assertRaises(acp_session.PermissionDenied):
                agent_geometry._parallel_preparation(inventory, {}, None, self.root, self.root)
        self.assertIsNone(owned_process.cancel_event.get())

    def test_crash_requires_explicit_recovery_and_keeps_the_original_input(self):
        with closing(self.thread("crash")) as thread, self.assertRaises(DecisionError):
            thread.ask("one", "Use the image", SCHEMA, images=[self.image])
        with closing(self.thread("ok", directory="crash")) as thread:
            with self.assertRaises(DecisionError):
                thread.ask("one", "Different task", SCHEMA)
            self.assertEqual(len(self.prompts()), 1)
            thread.resume_failed("one")
            self.assertEqual(thread.ask("one", "Different task", SCHEMA)["label"], "chair")
        first, second = self.prompts()
        self.assertIn("Use the image", second[0]["text"])
        self.assertEqual(first[1], second[1])

    def test_timeout_and_guard_cancel_the_agent(self):
        for scenario, error in [("wait", DecisionError), ("guard", OutputGuardError)]:
            with self.subTest(scenario=scenario), closing(self.thread(scenario, timeout=2)) as thread:
                with self.assertRaises(error):
                    thread.ask("first", "Test", SCHEMA)
                self.assertEqual(self.history()[-1]["method"], "session/cancel")
                self.assertFalse(list(thread.directory.rglob("answer.json")))

    @patch.object(runtime, "gpu_compute_modes", return_value={0: "Default", 1: "Default"})
    def test_adapter_inherits_the_lease_and_a_second_job_uses_another_device(self, _):
        lock = str(self.root / "gpu-{gpu}.lock")
        with patch.dict(os.environ):
            os.environ.pop("AHA3D_GPU_BROKER", None)
            with runtime.gpu_slot(lock, [0]), closing(self.thread("ok")) as thread:
                thread.ask("one", "Test", SCHEMA)
                leases = runtime.gpu_lease_fds()
                self.assertTrue(leases)
                for fd in leases:
                    path = Path(f"/proc/{thread.thread_id}/fd/{fd}")
                    self.assertEqual(path.resolve(), Path(f"/proc/self/fd/{fd}").resolve())
                with runtime.gpu_slot(lock, [0, 1]) as other:
                    self.assertEqual(other, 1)
            with runtime.gpu_slot(lock, [0, 1]) as released:
                self.assertEqual(released, 0)

    def test_cancelled_failed_and_crashed_turns_are_never_decisions(self):
        for scenario in ("cancel", "crash", "max_tokens", "refusal", "auth", "startup"):
            with self.subTest(scenario=scenario), closing(self.thread(scenario)) as thread:
                count = len(self.prompts()) if self.requests.exists() else 0
                with self.assertRaises(CancelledError if scenario == "cancel" else DecisionError):
                    thread.ask("first", "Test", SCHEMA)
                self.assertFalse(list(thread.directory.rglob("answer.json")))
                self.assertLessEqual(len(self.prompts()) - count, 1)
                with self.assertRaises(DecisionError):
                    thread.ask("first", "Test", SCHEMA)

    def test_one_time_permission_is_scoped(self):
        with closing(self.thread("permission")) as thread:
            thread.enable_local_tools(self.root, "Work here.", writable="workspace")
            self.assertEqual(thread.ask("one", "Edit", SCHEMA)["label"], "chair")
            self.assertEqual(self.history()[-1]["result"]["outcome"]["optionId"], "once")
        with closing(self.thread("escape")) as thread:
            thread.enable_local_tools(self.root, "Work here.", writable="workspace")
            with self.assertRaisesRegex(DecisionError, "disallowed"):
                thread.ask("two", "Edit", SCHEMA)
            self.assertEqual(self.history()[-1]["result"]["outcome"]["outcome"], "cancelled")

    def test_capacity_retry_and_exhaustion(self):
        with closing(self.thread("busy")) as thread:
            self.assertEqual(thread.ask("one", "Try", SCHEMA)["label"], "chair")
        self.assertEqual(len(self.prompts()), 2)
        with closing(self.thread("rate")) as thread, self.assertRaises(acp_session.CapacityError):
            thread.ask("one", "Try", SCHEMA)
        self.assertEqual(len(self.prompts()), 5)

    def test_unavailable_usage_and_explicit_token_limits(self):
        with closing(self.thread("unmetered")) as thread:
            thread.ask("one", "Test", SCHEMA)
            self.assertFalse(thread.usage()["accounting_available"])
            self.assertNotIn("total_tokens", thread.usage())
        with closing(self.thread("unmetered", directory="budgeted", budget=20)) as thread:
            with self.assertRaises(BudgetStop):
                thread.ask("one", "Test", SCHEMA)
        with closing(self.thread("ok", budget=20)) as thread:
            with self.assertRaisesRegex(BudgetStop, "unconfirmed"):
                thread.ask("next", "Test", SCHEMA)
        self.assertEqual(len(self.prompts()), 2)

    def test_shared_worker_budget_and_resume(self):
        def worker(name):
            with closing(self.thread("ok", directory=name, budget=13)) as thread:
                try:
                    return thread.ask("first", "Test", SCHEMA)
                except BudgetStop:
                    return None

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(worker, ["left", "right"]))
        self.assertCountEqual(results, [{"label": "chair"}, None])
        self.assertEqual(len(self.prompts()), 1)
        self.assertIsNone(worker("later"))
        self.assertEqual(len(self.prompts()), 1)
        self.assertEqual(read(self.ledger), {"limit": 13, "spent": 13})

    def test_overspent_turn_is_not_accepted(self):
        with closing(self.thread("ok", budget=10)) as thread:
            with self.assertRaisesRegex(BudgetStop, "13 tokens"):
                thread.ask("first", "Test", SCHEMA)
            self.assertFalse(list(thread.directory.rglob("answer.json")))
        self.assertEqual(read(self.ledger)["spent"], 13)


if __name__ == "__main__":
    unittest.main()
