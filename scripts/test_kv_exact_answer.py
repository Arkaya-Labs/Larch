"""Tests for scripts/kv_exact_answer.py against a fake server: python3 -m unittest scripts/test_kv_exact_answer.py -v"""

import http.server
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = pathlib.Path(__file__).resolve().parent


class Recall(unittest.TestCase):
    def ask_all(self, *replies):
        """The script's (exit code, summary line, --out) over a server that gives question i replies[i]: the content
        with {id} for the right record ID and its finish_reason, or an HTTP status."""
        todo = list(replies)

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                text = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["messages"][0]["content"]
                name = re.search(r"account ID of (.+?), exactly", text).group(1)
                rid = re.search(rf"account ID of {name} is (KX-\S+?)\.", text).group(1)
                reply = todo.pop(0)
                if isinstance(reply, int):
                    self.send_error(reply)
                    return
                content, why = reply
                body = json.dumps({"choices": [{"message": {"content": content.replace("{id}", rid)}, "finish_reason": why}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as d:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            out = pathlib.Path(d) / "out.json"
            p = subprocess.run([sys.executable, str(HERE / "kv_exact_answer.py"), "--url", f"http://127.0.0.1:{server.server_port}",
                                "--tokens", "300", "--docs", str(len(replies) // 2), "--out", str(out)],
                               capture_output=True, text=True, timeout=60)
            server.shutdown()
            self.assertTrue(out.exists(), p.stderr)
            return p.returncode, p.stdout, json.loads(out.read_text())

    def test_a_cut_reply_is_no_answer(self):
        code, line, out = self.ask_all(("{id}", "stop"), ("<think>\nIt is KX-0000000-A? No.\n</think>\n\n{id}", "stop"),
                                       ("<think>\nThe record says {id}, but", "length"), ("The record says {id}, but", "length"),
                                       # Thinking the template opened, closed by the reply; then a wrong answer.
                                       ("KX-0000000-A? No.</think>{id}", "stop"), ("KX-0000000-A", "stop"))
        self.assertEqual([r["pass"] for r in out["results"]], [True, True, None, None, True, False])
        self.assertEqual((code, out["passed"], out["no_answer"], out["errors"], out["total"]), (0, 3, 2, 0, 6))
        self.assertIn("3/6 exact answers at ~300 tokens; 2 without an answer", line)

    def test_a_failed_request_keeps_the_other_results(self):
        code, line, out = self.ask_all(("{id}", "stop"), ("{id}", "stop"), 500, ("{id}", "stop"))
        self.assertEqual([r["pass"] for r in out["results"]], [True, True, None, True])
        self.assertIn("500", out["results"][2]["error"])
        self.assertEqual((code, out["passed"], out["no_answer"], out["errors"], out["total"]), (1, 3, 0, 1, 4))
        self.assertIn("3/4 exact answers at ~300 tokens; 1 requests failed", line)


if __name__ == "__main__":
    unittest.main()
