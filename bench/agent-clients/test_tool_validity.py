"""tool_validity.py against a stub server: python3 -m unittest bench/agent-clients/test_tool_validity.py"""

import http.server
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import tool_validity as tv  # noqa: E402

# One reply per class the script tells apart, served in turn.
REPLIES = [
    {"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py", "start_line": 3}'}}]},
    {"tool_calls": [{"function": {"name": "read_file", "arguments": '{"path": "a.py"'}}]},
    {"tool_calls": [{"function": {"name": "write_todo",
                                  "arguments": '{"items": [{"id": 1, "text": "x", "status": "later"}]}'}}]},
    {"tool_calls": [{"function": {"name": "delete_repo", "arguments": "{}"}}]},
    {"content": '<tool_call>{"name": "search", "arguments": {"query": "TODO"}}</tool_call>'},
    {"content": "Done."},
]


class Stub(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.seen.append(body)
        i = len(Stub.seen) - 1
        if i >= len(REPLIES):
            self.send_response(500)
            self.end_headers()
            return
        out = json.dumps({"choices": [{"message": {"role": "assistant", **REPLIES[i]}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class ToolValidity(unittest.TestCase):
    def test_each_class_is_told_apart(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = os.path.join(os.path.dirname(__file__), f".tv-test-{os.getpid()}.jsonl")
        try:
            tv.main(["--base", f"http://127.0.0.1:{server.server_port}/v1", "--model", "m",
                     "--turns", "7", "--concurrency", "1", "--out", out,
                     "--extra", '{"chat_template_kwargs": {"enable_thinking": false}}'])
            with open(out) as f:
                classes = [json.loads(line)["class"] for line in f]
        finally:
            server.shutdown()
            if os.path.exists(out):
                os.remove(out)
        self.assertEqual(classes, ["valid", "bad_json", "schema", "unknown_tool", "in_content",
                                   "no_call", "error"])
        self.assertEqual(Stub.seen[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(len(Stub.seen[0]["tools"]), 5)

    def test_schema_checks(self):
        edit = tv.SCHEMAS["edit_file"]
        self.assertIsNone(tv.check({"path": "a", "edits": [{"old": "x", "new": "y"}]}, edit))
        self.assertIn("missing", tv.check({"path": "a"}, edit))
        self.assertIn("unknown key", tv.check({"path": "a", "edits": [], "force": True}, edit))
        self.assertIn("not integer", tv.check({"query": "q", "max_results": True}, tv.SCHEMAS["search"]))


if __name__ == "__main__":
    unittest.main()
