"""tool_validity.py against a stub server: python3 -m unittest bench/agent-clients/test_tool_validity.py"""

import http.server
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import tool_validity as tv

CUT = "cut short"
# One reply per class the script tells apart, served in turn; then the replies that once ended a
# worker thread, each now one turn's class.
REPLIES = [
    ({"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py", "start_line": 3}'}}]},
     "valid"),
    ({"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py"'}}]}, "bad_json"),
    ({"tool_calls": [{"function": {"name": "write_todo",
                                   "arguments": '{"items": [{"id": 1, "text": "x", "status": "later"}]}'}}]},
     "schema"),
    ({"tool_calls": [{"function": {"name": "delete_repo", "arguments": "{}"}}]}, "unknown_tool"),
    ({"content": '<tool_call>{"name": "search", "arguments": {"query": "TODO"}}</tool_call>'}, "in_content"),
    ({"content": "Done."}, "no_call"),
    ({"content": "<think>Let me think about which", "finish_reason": "length"}, "length"),
    ({"content": [{"type": "text", "text": '<function=search>'}]}, "in_content"),
    ({"tool_calls": [{"function": {"name": "search", "arguments": {"query": "q"}}}]}, "bad_json"),
    (None, "error"),
    (CUT, "error"),
]
SEEN = []


class Stub(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        SEEN.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        i = len(SEEN) - 1
        if i >= len(REPLIES):
            self.send_response(500)
            self.end_headers()
            return
        reply = REPLIES[i][0]
        if reply == CUT:
            # Fewer bytes than the length promised: http.client's IncompleteRead.
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"choices": [')
            return
        finish = (reply or {}).pop("finish_reason", "stop")
        message = None if reply is None else {"role": "assistant", **reply}
        out = json.dumps({"choices": [{"message": message, "finish_reason": finish}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class ToolValidity(unittest.TestCase):
    def test_each_class_is_told_apart_and_every_turn_counted(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "run.jsonl")
            try:
                code = tv.main(["--base", f"http://127.0.0.1:{server.server_port}/v1", "--model", "m",
                                "--turns", str(len(REPLIES) + 1), "--concurrency", "1", "--out", out,
                                "--note=larch serve --tool-grammar",
                                "--extra", '{"chat_template_kwargs": {"enable_thinking": false}}'])
            finally:
                server.shutdown()
            with open(out) as f:
                config, *records = [json.loads(line) for line in f]
        self.assertEqual(code, 0)
        self.assertEqual([r["class"] for r in records], [c for _, c in REPLIES] + ["error"])
        self.assertEqual(records[6]["finish"], "length")
        self.assertIn("not a string", records[8]["detail"])
        self.assertIn("IncompleteRead", records[10]["detail"])
        self.assertEqual(config["config"]["note"], "larch serve --tool-grammar")
        self.assertEqual(config["config"]["extra"], {"chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(SEEN[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(len(SEEN[0]["tools"]), 5)

    def test_schema_checks(self):
        edit, search = tv.SCHEMAS["edit_file"], tv.SCHEMAS["search"]
        self.assertIsNone(tv.check({"path": "a", "edits": [{"old": "x", "new": "y"}]}, edit))
        self.assertIn("missing", tv.check({"path": "a"}, edit))
        self.assertIn("unknown key", tv.check({"path": "a", "edits": [], "force": True}, edit))
        self.assertIn("not integer", tv.check({"query": "q", "max_results": True}, search))
        self.assertIn("not integer", tv.check({"query": "q", "max_results": 2.5}, search))
        self.assertIsNone(tv.check({"query": "q", "max_results": 3.0}, search))
        # A valid JSON integer too large for a float is still an integer, not a request error.
        self.assertIsNone(tv.check({"query": "q", "max_results": 10**400}, search))

    def test_a_rename_says_one_name(self):
        import random
        for i in range(200):
            task = tv.rename(random.Random(i))
            old = task.split(" rename ")[1].split(" to ")[0]
            self.assertIn(f"'def {old}('", task)
            self.assertIn(f"to {old}_v", task)


if __name__ == "__main__":
    unittest.main()
