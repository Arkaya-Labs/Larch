"""baseline.py's TTFT rule: which event an OpenAI-engine run's TTFT timed."""
import importlib.util
import json
import pathlib
import unittest

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("baseline", HERE / "baseline.py")
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)


def run(params=None, started="2026-11-25T00:00:00Z", requests=()):
    return {"engine": "openai", "params": params or {}, "started_at": started, "requests": list(requests)}


class TtftOnText(unittest.TestCase):
    def test_the_field_decides_where_a_run_has_it(self):
        self.assertTrue(baseline.ttft_on_text(run({"ttft_on_text": True})))
        self.assertFalse(baseline.ttft_on_text(run({"ttft_on_text": False}, "2026-12-16T00:00:00Z")))

    def test_runs_before_14845f9_timed_the_first_event(self):
        self.assertFalse(baseline.ttft_on_text(run()))
        self.assertTrue(baseline.first_event_ttft(run()))

    def test_runs_from_14845f9_without_the_field_timed_text(self):
        self.assertTrue(baseline.ttft_on_text(run(started="2026-12-13T12:35:59Z")))
        self.assertTrue(baseline.ttft_on_text(run(requests=[{"t_first_event_ms": 1.0}])))

    def test_every_m18_splash_run_timed_text(self):
        root = HERE.parent / "bench/results/m18-splash-2026-12-13"
        files = sorted(root.glob("*.json"))
        self.assertEqual(len(files), 45)
        for f in files:
            self.assertTrue(baseline.ttft_on_text(json.loads(f.read_text())), f.name)


if __name__ == "__main__":
    unittest.main()
