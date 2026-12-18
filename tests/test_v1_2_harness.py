#!/usr/bin/env python3
"""Wave 1 — 16/16 CPU Unit Tests & Fail-Closed Negative Probes for FORGE-FLASH-NEXT-REAP v1.2."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

ROOT = Path("/Users/billyribeiro/forge-flash-next-reap")
TRAINER = ROOT / "trainer" / "colab_v1_2_max_qlora.py"
MANIFEST = ROOT / "data" / "v1_2_unified" / "V1_2_CORPUS_MANIFEST.json"
PY = sys.executable

ENV = {
    **os.environ,
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONPATH": f"{ROOT / 'trainer'}:{ROOT / 'scripts'}",
}


def run_trainer(*flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PY, str(TRAINER), "--dry-run", *flags],
        capture_output=True,
        text=True,
        env=ENV,
        check=False,
    )


class TestV12MaxQLoRAHarness(unittest.TestCase):
    # ---- Positive Core & Mathematical Proofs (1..4) ----

    def test_01_clean_dry_run_and_manifest_pass(self) -> None:
        self.assertTrue(MANIFEST.is_file(), f"Missing {MANIFEST}")
        m = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertTrue(m["four_tier_corpus_gate"]["all_passed"])
        self.assertEqual(m["four_tier_corpus_gate"]["frozen_benchmarks_count"], 15)
        self.assertEqual(
            m["pinned_chat_template_sha256"],
            "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
        )

        res = run_trainer()
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(res.stdout)
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["config"]["lora_r"], 64)
        self.assertEqual(data["config"]["lora_alpha"], 128)
        self.assertFalse(data["config"]["use_rslora"])
        self.assertEqual(data["config"]["optim"], "paged_adamw_8bit")
        self.assertEqual(data["config"]["ckpt_every"], 25)
        self.assertLess(data["grouped_mm_max_abs_diff"], 1e-3)
        self.assertEqual(data["packed_cross_doc_isolation"]["doc_a_max_output_diff"], 0.0)
        self.assertEqual(data["packed_cross_doc_isolation"]["max_cross_doc_grad"], 0.0)
        self.assertGreaterEqual(data["pack_stats"]["token_utilization"], 0.92)

    def test_02_grouped_mm_numerical_parity_strict(self) -> None:
        sys.path.insert(0, str(ROOT / "trainer"))
        import colab_v1_2_max_qlora as tr  # noqa: E402

        diff = tr.verify_grouped_mm_parity_numpy(num_experts=32, n_toks=128, d_in=64, d_inter=32, top_k=6)
        self.assertLess(diff, 1e-3, f"grouped_mm parity diff={diff} >= 1e-3")

    def test_03_packed_sequence_zero_cross_doc_leakage_and_utilization(self) -> None:
        sys.path.insert(0, str(ROOT / "trainer"))
        import colab_v1_2_max_qlora as tr  # noqa: E402

        iso = tr.verify_packed_cross_doc_isolation_numpy()
        self.assertEqual(iso["doc_a_max_output_diff"], 0.0)
        self.assertEqual(iso["max_cross_doc_grad"], 0.0)

        # Verify packing on real v1.2 SFT tokenized lengths (first 250 rows)
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file("/Users/billyribeiro/models/forgev1/tokenizer.json")
        sft_path = ROOT / "data" / "v1_2_unified" / "sft_train_v1_2.jsonl"
        examples = []
        with sft_path.open("r", encoding="utf-8") as f:
            for i, ln in enumerate(f):
                if i >= 250:
                    break
                r = json.loads(ln)
                txt = "\n".join(str(m.get("content", "")) for m in r["messages"])
                ids = tok.encode(txt).ids[:4096]
                if len(ids) >= 16:
                    examples.append((ids, list(ids)))
        packed, stats = tr.pack_sft_sequences(examples, max_len=4096)
        self.assertGreaterEqual(stats["token_utilization"], 0.92, f"Low utilization: {stats}")
        # Verify position_ids reset to 0 at every new doc boundary and boundary label is -100
        for pbin in packed[:10]:
            prev_doc = -2
            for pos, doc, lbl in zip(pbin["position_ids"], pbin["doc_ids"], pbin["labels"]):
                if doc >= 0 and doc != prev_doc:
                    self.assertEqual(pos, 0)
                    self.assertEqual(lbl, -100)
                prev_doc = doc

    def test_04_atomic_checkpoint_json_write(self) -> None:
        sys.path.insert(0, str(ROOT / "trainer"))
        import colab_v1_2_max_qlora as tr  # noqa: E402

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ckpt_meta.json"
            tr.atomic_write_json(p, {"step": 25, "loss": 1.05})
            self.assertTrue(p.is_file())
            self.assertFalse(p.with_suffix(".json.tmp").exists())
            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["step"], 25)

    # ---- 12 Fail-Closed Negative Probes (MUST exit rc=1 with FAIL_CLOSED) (5..16) ----

    def test_05_neg_unfrozen_router(self) -> None:
        res = run_trainer("--inject-unfrozen-router")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_06_neg_unfrozen_ple(self) -> None:
        res = run_trainer("--inject-unfrozen-ple")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_07_neg_unfrozen_mtp(self) -> None:
        res = run_trainer("--inject-unfrozen-mtp")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_08_neg_unfrozen_routed_experts(self) -> None:
        res = run_trainer("--inject-unfrozen-experts")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_09_neg_rslora_enabled(self) -> None:
        res = run_trainer("--inject-rslora")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_10_neg_bad_optimizer(self) -> None:
        res = run_trainer("--inject-bad-optim")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_11_neg_disabled_chunked_lm_head(self) -> None:
        res = run_trainer("--inject-no-chunked-lm-head")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_12_neg_bad_divpo_nll_weight(self) -> None:
        res = run_trainer("--inject-bad-nll-weight", "0.10")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_13_neg_divpo_no_length_norm(self) -> None:
        res = run_trainer("--inject-no-length-norm")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_14_neg_divpo_lr_too_high(self) -> None:
        res = run_trainer("--inject-high-divpo-lr", "5e-6")
        self.assertEqual(res.returncode, 1)
        self.assertIn("FAIL_CLOSED", res.stderr)

    def test_15_neg_nan_grad_and_conv1d_fallback(self) -> None:
        r_nan = run_trainer("--inject-nan-grad")
        self.assertEqual(r_nan.returncode, 1)
        self.assertIn("FAIL_CLOSED", r_nan.stderr)

        r_conv = run_trainer("--inject-conv1d-fallback")
        self.assertEqual(r_conv.returncode, 1)
        self.assertIn("FAIL_CLOSED", r_conv.stderr)

    def test_16_neg_slow_throughput_watchdog_and_divpo_collapse(self) -> None:
        r_slow = run_trainer("--inject-slow-throughput")
        self.assertEqual(r_slow.returncode, 1)
        self.assertIn("FAIL_CLOSED", r_slow.stderr)

        r_col = run_trainer("--inject-divpo-collapse")
        self.assertEqual(r_col.returncode, 1)
        self.assertIn("FAIL_CLOSED", r_col.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
