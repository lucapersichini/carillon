"""Reject stale/tampered numerical evidence before publication; no weights/network."""
import copy
import importlib.util
import json
import unittest
from pathlib import Path

_spec = importlib.util.spec_from_file_location("multi_sessions", Path(__file__).with_name("summarize-multi-sessions.py"))
analysis = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analysis)
EVIDENCE = Path(__file__).resolve().parents[1] / "docs/benchmarks/shared-multi-provider-results.json"


class EvidenceChecks(unittest.TestCase):
    @staticmethod
    def native(safe):
        sample = copy.deepcopy(safe)
        for event in sample["events"]:
            event["comparison"] = {"hidden": {"values": 2048, "max_abs_error": event["hidden_max_abs_error"]}, "logits": event["logits"]}
        sample["schema"] = "session-service-check-v1"
        sample["multi_workers"] = sample["workers"]
        return sample

    def setUp(self):
        self.evidence = json.loads(EVIDENCE.read_text())
        self.sample = self.native(self.evidence["host_samples_exploratory_pre_final_build"][0]["server"])

    def test_saved_evidence_satisfies_all_contracts(self):
        self.assertEqual(len(self.evidence["host_samples_exploratory_pre_final_build"]), 6)
        for raw in self.evidence["host_samples_exploratory_pre_final_build"]:
            output = analysis.service(self.native(raw["server"]), 4, 2, 2)
            self.assertEqual(len(output["events"]), 4)
        for raw in self.evidence.get("final_host_regressions", []):
            analysis.service(self.native(raw["server"]), 4, 2, 2, raw["dispatch_mode"]=="parallel")
        if "guests" in self.evidence:
            guest = self.evidence["guests"]
            self.assertTrue(guest["final_vms_off"])
            self.assertEqual(guest["temporary_rules_remaining"], 0)
            self.assertEqual(len(guest["trials"]), 6)
            self.assertEqual({(t["direction"],t["transport"]) for t in guest["trials"]}, {(d,t) for d in (0,1) for t in ("tls","persistent","quic")})
            for trial in guest["trials"]:
                analysis.service(self.native(trial["server"]), 10, 3, 1)

    def test_capacity_context_isolation_and_replay_are_not_optional(self):
        for mutate in (lambda s: s.update(final_sessions=1),
                       lambda s: s["cache"].update(peak_resident_bytes=2**63),
                       lambda s: s["events"][1].update(session_ordinal=s["events"][0]["session_ordinal"], position=0),
                       lambda s: s["stats"].update(replayed=0),
                       lambda s: s["multi_workers"][0].update(calls=0)):
            data = copy.deepcopy(self.sample)
            mutate(data)
            with self.assertRaises(ValueError):
                analysis.service(data, 4, 2, 2)

    def test_unknown_metadata_is_omitted_and_nonfinite_values_rejected(self):
        self.sample["hostname"] = "private-host-must-not-escape"
        self.sample["events"][0]["private_path"] = "private-host-must-not-escape"
        safe = analysis.service(self.sample, 4, 2, 2)
        self.assertNotIn("private-host-must-not-escape", json.dumps(safe))
        self.sample["events"][0]["wall_ms"] = float("nan")
        with self.assertRaises(ValueError):
            analysis.service(self.sample, 4, 2, 2)


if __name__ == "__main__":
    unittest.main()
