"""Adversarial tests for the resident full-prefill protocol."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bench_cuda_prefill as bench
import bench_prefill as generic


class Protocol(unittest.TestCase):
    def setUp(self):
        self.cases = [dict(id=str(i), ids=[1, 2, i], digest=bench.token_digest([1, 2, i]),
                           expected=[5] if i == 3 else None) for i in (3, 4)]
        self.rows = []
        for k, case, first in bench.schedule(self.cases, 24, 19):
            x = dict(prompt_digest=case["digest"], prompt_tokens=3, token_ids=[5])
            m = dict(**x, prefill_ms=1.0 if k >= 0 else 12., prefill_tokens=3, reused_prefix_tokens=0,
                     weight_bytes=bench.WEIGHTS, kv_bytes=bench.CACHE, status="ok", device="cuda",
                     kv_dtype="fp16", deterministic=True, chat_format="raw", generated_tokens=1,
                     token_digest=bench.token_digest([5]))
            self.rows.append(dict(id=case["id"], turn=k, marrow_first=first, marrow=m,
                                  torch=dict(**x, prefill_ms=2.), torch_clock=dict(sm_mhz=1100),
                                  marrow_clock=dict(sm_mhz=1100)))

    def score(self, rows):
        return bench.audit(rows, self.cases, 1, 24, 19)

    def test_schedule_and_warmups(self):
        stats = self.score(self.rows)
        for key, summary in stats.items():
            self.assertEqual(summary["pairs"], 24)
            self.assertEqual(summary["wins"], 24)
            self.assertTrue(summary["stable_win"])
            self.assertEqual(sum(row["marrow_first"] for row in self.rows
                                 if row["turn"] >= 0 and row["id"] == key), 12)
        with self.assertRaises(ValueError):
            list(bench.schedule(self.cases, 23, 19))

    def test_no_missing_duplicate_or_reordered_pairs(self):
        for rows in ([], self.rows[:-1], self.rows[2:], self.rows + self.rows[:1],
                     self.rows[:-1] + self.rows[:1], self.rows[::-1]):
            with self.assertRaises(ValueError):
                self.score(rows)

    def test_stale_prefix_and_wrong_ids(self):
        for k, v in (("prompt_digest", bench.token_digest([3, 2, 1])), ("prompt_tokens", 2),
                     ("reused_prefix_tokens", 1), ("reused_prefix_tokens", False),
                     ("prefill_tokens", 2), ("prefill_tokens", None), ("status", "failed"),
                     ("device", "cpu"), ("kv_dtype", "f32"), ("cpu_layers", 1), ("chat_format", "auto"),
                     ("kv_bytes", 0), ("weight_bytes", 0), ("token_ids", []), ("deterministic", False)):
            rows = copy.deepcopy(self.rows)
            rows[-1]["marrow"][k] = v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                self.score(rows)
        del self.rows[0]["marrow"]["reused_prefix_tokens"]
        with self.assertRaises(ValueError):
            self.score(self.rows)

    def test_nonfinite_or_missing_timings(self):
        for engine in ("marrow", "torch"):
            for bad in (float("nan"), float("inf"), 0, -1, True, None):
                rows = copy.deepcopy(self.rows)
                rows[0][engine]["prefill_ms"] = bad
                with self.assertRaises(ValueError):
                    self.score(rows)
        self.rows[1]["torch_clock"]["sm_mhz"] = 0
        with self.assertRaises(ValueError):
            self.score(self.rows)

    def test_output_drift_and_late_corruption(self):
        for index in (0, -1):
            rows = copy.deepcopy(self.rows)
            rows[index]["torch"]["token_ids"] = [6]
            with self.assertRaises(ValueError):
                self.score(rows)
        self.cases[0]["ids"][-1] += 1
        with self.assertRaises(ValueError):
            self.score(self.rows)

    def test_order_effect_prevents_win(self):
        for row in self.rows:
            if row["marrow_first"]:
                row["marrow"]["prefill_ms"] = 2.1
        for s in self.score(self.rows).values():
            self.assertLess(s["median_delta_ms"], 0)
            self.assertFalse(s["stable_win"])
        self.rows[0]["marrow_first"] = not self.rows[0]["marrow_first"]
        with self.assertRaises(ValueError):
            self.score(self.rows)

    def test_independent_diagnostics_cannot_hide_or_score_disagreements(self):
        for r in self.rows:
            if r["id"] == "4":
                r["torch"]["token_ids"] = [8]
        with self.assertRaises(ValueError):
            self.score(self.rows)
        result = bench.audit(self.rows, self.cases, 1, 24, 19, by_case=True)
        self.assertEqual(result["3"]["pairs"], 24)
        self.assertEqual(result["4"], dict(parity_pass=False, marrow_ids=[5], torch_ids=[8]))
        self.rows[-1]["torch"]["token_ids"] = [1]
        with self.assertRaises(ValueError):
            bench.audit(self.rows, self.cases, 1, 24, 19, by_case=True)

    def test_reference_layout(self):
        self.assertEqual(bench.TORCH_WEIGHTS, 1192099840)
        self.assertEqual(bench.WEIGHTS, 1192230912)
        self.assertEqual(bench.CACHE, 471597056)
        self.rows[0]["marrow"]["weight_bytes"] = bench.TORCH_WEIGHTS
        with self.assertRaises(ValueError):
            self.score(self.rows)

    def test_reports_replay_identically_and_fail_closed(self):
        import check_cuda_prefill as check
        cases = copy.deepcopy(self.cases)
        cases[0]["expected"] = [5] * 16
        batches = [dict(tokens=1, rows=self.rows)]
        long_rows = []
        for turn, case, first in bench.schedule(cases[:1], 24, 19):
            r = copy.deepcopy(next(x for x in self.rows if x["id"] == case["id"]))
            r.update(turn=turn, marrow_first=first)
            for engine in ("marrow", "torch"):
                r[engine]["token_ids"] = [5] * 16
            r["marrow"].update(generated_tokens=16, token_digest=bench.token_digest([5] * 16),
                               decode_tok_s=100.)
            long_rows.append(r)
        batches.append(dict(tokens=16, rows=long_rows))
        for batch in batches:
            for r in batch["rows"]:
                r.update(marrow_wall_ms=25, torch_wall_ms=25)
        common = dict(complete=True, model_sha256=bench.MODEL_SHA, gpu="local", os="ls",
                      files={}, sources={"qwen_prefill_torch.py": "same"}, tokenizer="test", git="ref", runner="one", cubin="two",
                      metric="first", passes=24, seed=19, warmups=bench.WARMUPS, context=bench.CONTEXT,
                      cases=cases, batches=batches, summary={"1": self.score(self.rows),
                      "16": bench.audit(long_rows, cases[:1], 16, 24, 19)})
        info = dict(backend="inductor", torch="version", cuda="version", gpu="local", context=bench.CONTEXT,
                    kv_bytes=bench.CACHE, weight_bytes=bench.TORCH_WEIGHTS, device="cuda", dtype="float16",
                    cuda_graph_replay=True, fullgraph=True, decode_attended_limits={})
        g = dict(**common, peer=dict(**info, attention="gqa"))
        s = copy.deepcopy(dict(**common, peer=dict(**info, attention="sdpa")))
        self.assertEqual(check.compare(g, s, cases)["pairs_per_case"], 24)
        prior = copy.deepcopy([g, s])
        for old in prior:
            old["batches"][0]["rows"] = old["batches"][0]["rows"][:8]
            for r in old["batches"][0]["rows"]:
                if r["id"] == "4":
                    r["torch"]["token_ids"] = [8]
        report = check.compare(g, s, cases)
        with self.assertRaises(ValueError):
            check.check_repeat([g, s], prior, report)
        repeated = check.check_repeat([g, s], prior, report, by_case=True)
        self.assertFalse(repeated["parity_pass"])
        self.assertEqual(repeated["failed_cases"]["gqa"], ["4"])
        self.assertNotIn("wins", repeated["gqa"]["1"]["4"])
        self.assertEqual(repeated["sdpa"]["1"]["3"]["wins"], 24)
        for field, bad in (("complete", False), ("runner", "other"), ("batches", batches[:1])):
            with self.assertRaises(ValueError):
                check.compare(g, {**s, field: bad}, cases)
        with self.assertRaises(ValueError):
            check.compare(g, {**s, "peer": dict(s["peer"], weight_bytes=bench.WEIGHTS)}, cases)
        s["summary"]["1"]["3"]["wins"] = 23
        with self.assertRaises(ValueError):
            check.compare(g, s, cases)
        s["summary"]["1"]["3"]["wins"] = 24
        s["batches"][0]["rows"][7]["torch_wall_ms"] = 0.01
        with self.assertRaises(ValueError):
            check.compare(g, s, cases)

    def test_generic_protocol(self):
        self.assertEqual(len(generic.schedule(2, 3)), 12)
        self.assertEqual(len(generic.schedule(2, 3, single=True)), 6)
        with self.assertRaises(ValueError):
            generic.summarize([dict(matches=False)])
        m = self.rows[0]["marrow"].copy()
        m.update(token_ids=[5, 6], generated_tokens=2, token_digest=bench.token_digest([5, 6]),
                 decode_tok_s=float("nan"))
        with self.assertRaises(ValueError):
            generic.validate_independent(m, 2, 5)
        m["decode_tok_s"] = 55
        generic.validate_independent(m, 2, 5)
        with self.assertRaises(ValueError):
            generic.validate_independent(m, 2, 4)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8", errors="replace")
    unittest.main()
