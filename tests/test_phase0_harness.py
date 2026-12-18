#!/usr/bin/env python3
"""CPU Unit Tests & Fail-Closed Negative Probes for Forge-Flash-Next-REAP v1 Phase 0."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
PY = sys.executable
ENV = {
    **os.environ,
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": (
        f"{ROOT / 'trainer'}:{ROOT / 'scripts'}:"
        "/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages"
    ),
}


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, env=ENV, check=False)


class TestPhase0Harness(unittest.TestCase):
    def test_01_calibration_manifest_zero_leakage(self) -> None:
        m_path = ROOT / "data" / "reap_calibration" / "CALIBRATION_MANIFEST.json"
        self.assertTrue(m_path.is_file())
        m = json.loads(m_path.read_text())
        self.assertEqual(m["total_leakage_hits"], 0)
        self.assertEqual(m["frozen_benchmarks_count"], 15)
        self.assertEqual(m["target_calibration"]["rows"], 1200)
        self.assertEqual(m["legacy_contrast_probes"]["rows"], 200)
        self.assertEqual(m["target_calibration"]["stratum_counts"]["v11_sft_domain"], 540)
        self.assertEqual(
            m["target_calibration"]["stratum_counts"]["design_sft"]
            + m["target_calibration"]["stratum_counts"]["design_nov30_spec"],
            420,
        )
        self.assertEqual(m["target_calibration"]["stratum_counts"]["general_reasoning_anchor"], 240)

    def test_02_stream_reap_dry_run_pass(self) -> None:
        out_dir = ROOT / "reports" / "reap_dry_run_out"
        res = run_cmd([PY, str(ROOT / "scripts" / "stream_contrastive_reap.py"), "--dry-run", "--out-dir", str(out_dir)])
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["trunk_experts"], 12)
        self.assertEqual(data["mtp_experts"], 16)
        self.assertEqual(data["nan_inf_tensors"], 0)
        cfg = json.loads((out_dir / "config.json").read_text())
        self.assertEqual(cfg["text_config"]["num_experts"], 12)
        self.assertEqual(cfg["text_config"]["mtp_num_experts"], 16)

    def test_03_stream_reap_fail_closed_on_nan(self) -> None:
        out_dir = ROOT / "reports" / "reap_dry_run_nan_probe"
        res = run_cmd([PY, str(ROOT / "scripts" / "stream_contrastive_reap.py"), "--dry-run", "--inject-nan", "--out-dir", str(out_dir)])
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_04_sft_dry_run_pass(self) -> None:
        res = run_cmd([PY, str(ROOT / "trainer" / "train_flash_next_reap_sft.py"), "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["total_rows"], 4670)
        self.assertTrue(data["guardrails"]["router_frozen"])
        self.assertTrue(data["guardrails"]["ple_frozen"])
        self.assertTrue(data["guardrails"]["mtp_frozen"])
        self.assertFalse(data["guardrails"]["use_rslora"])
        self.assertEqual(data["guardrails"]["optim"], "paged_adamw_8bit")

    def test_05_sft_negative_probes_fail_closed(self) -> None:
        for flag in (
            "--inject-unfrozen-router",
            "--inject-unfrozen-ple",
            "--inject-unfrozen-mtp",
            "--inject-rslora",
            "--inject-bad-optim",
        ):
            res = run_cmd([PY, str(ROOT / "trainer" / "train_flash_next_reap_sft.py"), "--dry-run", flag])
            self.assertEqual(res.returncode, 1, f"Expected rc=1 for {flag}, got {res.returncode}")
            self.assertIn("FAIL_CLOSED", res.stderr)

    def test_06_divpo_dry_run_pass(self) -> None:
        res = run_cmd([PY, str(ROOT / "trainer" / "train_flash_next_reap_divpo.py"), "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["total_pairs"], 292)
        self.assertEqual(data["guardrails"]["nll_weight"], 0.30)
        self.assertTrue(data["guardrails"]["length_norm"])

    def test_07_divpo_negative_probes_fail_closed(self) -> None:
        for flag in (
            "--inject-unfrozen-router",
            "--inject-unfrozen-ple",
            "--inject-unfrozen-mtp",
            "--inject-rslora",
            "--inject-zero-nll",
        ):
            res = run_cmd([PY, str(ROOT / "trainer" / "train_flash_next_reap_divpo.py"), "--dry-run", flag])
            self.assertEqual(res.returncode, 1, f"Expected rc=1 for {flag}, got {res.returncode}")
            self.assertIn("FAIL_CLOSED", res.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
