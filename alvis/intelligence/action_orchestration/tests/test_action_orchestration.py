from __future__ import annotations
import unittest
from alvis.intelligence.action_orchestration import ActionDefinition, ActionOrchestrator, ExecutionStatus

class ActionOrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.orchestrator = ActionOrchestrator()
        self.orchestrator.register(ActionDefinition(
            "format_text", lambda args: {"formatted": args["text"].strip().upper()},
            required_arguments=("text",), requires_approval=False))
        self.orchestrator.register(ActionDefinition(
            "publish_note", lambda args: self.calls.append(args["note"]) or {"published": True},
            required_arguments=("note",), required_permissions=frozenset({"notes:publish"})))

    def test_registered_action_runs(self):
        requested = self.orchestrator.request("format_text", {"text": " hello "}, actor="user")
        self.assertEqual(requested.status, ExecutionStatus.PENDING)
        result = self.orchestrator.execute(requested.id)
        self.assertEqual(result.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(result.result, {"formatted": "HELLO"})

    def test_side_effect_requires_permission_and_approval(self):
        with self.assertRaises(PermissionError):
            self.orchestrator.request("publish_note", {"note": "x"}, actor="user")
        requested = self.orchestrator.request("publish_note", {"note": "hello"},
            actor="user", permissions={"notes:publish"})
        self.assertEqual(requested.status, ExecutionStatus.WAITING_APPROVAL)
        with self.assertRaises(PermissionError): self.orchestrator.execute(requested.id)
        self.orchestrator.approve(requested.id, approver="reviewer")
        result = self.orchestrator.execute(requested.id)
        self.assertEqual(result.status, ExecutionStatus.SUCCEEDED)
        self.assertEqual(self.calls, ["hello"])

    def test_unknown_action_is_never_resolved_dynamically(self):
        with self.assertRaises(KeyError):
            self.orchestrator.request("os.system", {"cmd": "ignored"}, actor="user")

    def test_argument_schema_is_strict(self):
        with self.assertRaises(ValueError):
            self.orchestrator.request("format_text", {}, actor="user")
        with self.assertRaises(ValueError):
            self.orchestrator.request("format_text", {"text": "x", "extra": True}, actor="user")

    def test_handler_failure_does_not_leak_message(self):
        def broken(_args): raise RuntimeError("private token: do-not-leak")
        self.orchestrator.register(ActionDefinition("broken", broken, requires_approval=False))
        requested = self.orchestrator.request("broken", {}, actor="user")
        failed = self.orchestrator.execute(requested.id)
        self.assertEqual(failed.status, ExecutionStatus.FAILED)
        self.assertEqual(failed.error_code, "RuntimeError")
        self.assertNotIn("do-not-leak", repr(failed))

    def test_cancellation_prevents_execution(self):
        requested = self.orchestrator.request("publish_note", {"note": "secret"},
            actor="user", permissions={"notes:publish"})
        self.orchestrator.cancel(requested.id, actor="user")
        with self.assertRaises(ValueError): self.orchestrator.execute(requested.id)
        self.assertEqual(self.calls, [])

    def test_terminal_execution_cannot_be_replayed(self):
        requested = self.orchestrator.request("format_text", {"text": "x"}, actor="user")
        self.orchestrator.execute(requested.id)
        with self.assertRaises(ValueError): self.orchestrator.execute(requested.id)

    def test_audit_trail_omits_arguments(self):
        requested = self.orchestrator.request("format_text", {"text": "private"}, actor="user")
        self.orchestrator.execute(requested.id)
        events = self.orchestrator.audit_log
        self.assertEqual([e.event for e in events], ["requested", "started", "succeeded"])
        self.assertNotIn("private", repr(events))

    def test_capacity_and_json_validation(self):
        tiny = ActionOrchestrator(max_executions=1)
        tiny.register(ActionDefinition("noop", lambda args: {"ok": True}, requires_approval=False))
        tiny.request("noop", {}, actor="user")
        with self.assertRaises(ValueError): tiny.request("noop", {}, actor="user")
        with self.assertRaises(TypeError):
            self.orchestrator.request("format_text", {"text": object()}, actor="user")

if __name__ == "__main__": unittest.main()
