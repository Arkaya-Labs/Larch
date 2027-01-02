"""baseline.py's compare step on committed runs: what it refuses, and the busy rate it prints beside the whole run's."""
import copy
import importlib.util
import json
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("baseline", HERE / "baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

RESULTS = HERE.parent / "bench/results"
SWEEP = RESULTS / "fresh-sweep-2026-11-25"
LARCH, LLAMA = SWEEP / "wsl5070-m1-larch-w4-8-r1.json", SWEEP / "wsl5070-m1-llama-w4-8-r1.json"
CACHED = RESULTS / "final-sweep/wsl5070-m1-larch-cacheon-w4-8-r1.json"


def problems(larch, path=LARCH):
    return baseline.compare_problems([str(path), str(LLAMA)], [larch, json.loads(LLAMA.read_text())])


class Refusals(unittest.TestCase):
    def setUp(self):
        self.larch = json.loads(LARCH.read_text())

    def refused(self, why):
        bad = problems(self.larch)
        self.assertTrue(any(why in b for b in bad), bad)

    def test_a_clean_pair_of_one_row_is_accepted(self):
        self.assertEqual(problems(self.larch), [])

    def test_a_changed_prompt_is_refused(self):
        self.larch["requests"][3]["prompt_sha256"] = "0" * 64
        self.refused("hash or length off the manifest")

    def test_an_answer_one_token_short_is_refused(self):
        self.larch["requests"][3]["gen_tokens"] -= 1
        self.refused("hash or length off the manifest")

    def test_a_failed_request_is_refused(self):
        self.larch["requests"][3]["error"] = "Internal(2)"
        self.refused("error 'Internal(2)'")

    def test_a_missing_request_is_refused(self):
        self.larch["requests"].pop()
        self.refused("199 distinct requests of 199, the manifest expects exactly 200")

    def test_failures_only_the_summary_counts_are_refused(self):
        self.larch["summary"]["failures"] = 1
        self.refused("1 failed")

    def test_reused_prompt_tokens_are_refused_in_a_row_that_reuses_nothing(self):
        cached = json.loads(CACHED.read_text())
        self.assertFalse(cached["cache_prompt"])
        self.assertGreater(cached["summary"]["cached_tokens"], 0)
        bad = problems(cached, CACHED)
        self.assertTrue(any("cached" in b for b in bad), bad)


def answer(client, submit, first, done, gen):
    return {"client": client, "error": None, "t_submit_ms": submit, "t_first_ms": first, "t_done_ms": done, "gen_tokens": gen}


class BusyRate(unittest.TestCase):
    # Two clients at 100 tok/s each. In `tail` client 1 has one more answer, alone and four times slower.
    even = [answer(0, 0.0, 0.0, 1000.0, 101), answer(1, 0.0, 0.0, 1000.0, 101)]
    tail = [*even, answer(1, 1000.0, 1000.0, 5000.0, 101)]

    def test_a_slow_end_changes_the_whole_run_and_not_the_busy_rate(self):
        whole = lambda reqs: sum(r["gen_tokens"] for r in reqs) / max(r["t_done_ms"] for r in reqs) * 1000  # noqa: E731
        self.assertGreater(whole(self.even), 3 * whole(self.tail))
        self.assertAlmostEqual(baseline.busy_tok_s({"requests": self.even}), 202.0)
        self.assertAlmostEqual(baseline.busy_tok_s({"requests": self.tail}), 202.0)

    def test_failed_requests_give_no_tokens(self):
        failed = {**answer(0, 0.0, None, 500.0, 50), "error": "Cancelled"}
        self.assertAlmostEqual(baseline.busy_tok_s({"requests": [*self.even, failed]}), 202.0)

    def test_an_answer_of_no_tokens_gives_none(self):
        # --natural-eos: the model may end at once, so there is no first token to time.
        empty = answer(0, 0.0, None, 500.0, 0)
        self.assertAlmostEqual(baseline.busy_tok_s({"requests": [*self.even, empty]}), 202.0)

    def test_a_one_token_answer_that_ends_the_busy_part_counts(self):
        self.assertAlmostEqual(baseline.busy_tok_s({"requests": [answer(0, 0.0, 500.0, 500.0, 1)]}), 2.0)

    def test_the_published_busy_rates(self):
        # docs/performance.md, Llama 3.1 8B at 8: the mean of 2 runs a side.
        for engine, want in (("larch", 668), ("llama", 628)):
            runs = [json.loads((SWEEP / f"wsl5070-m1-{engine}-w4-8-r{r}.json").read_text()) for r in (1, 2)]
            self.assertEqual(round(sum(map(baseline.busy_tok_s, runs)) / 2), want)

    def test_compare_prints_both_rates(self):
        run = json.loads(LARCH.read_text())
        head, row = baseline.compare_table([str(LARCH)], [run])
        self.assertIn("busy tok/s", head)
        self.assertIn(f"{run['summary']['agg_tok_s']:.2f}", row)
        self.assertIn(f"{baseline.busy_tok_s(run):.2f}", row)


if __name__ == "__main__":
    unittest.main()
