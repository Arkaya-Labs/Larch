"""Tests for scripts/release-manifest.py: python3 -m unittest scripts/test_release_manifest.py -v"""

import argparse
import contextlib
import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("release_manifest", HERE / "release-manifest.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)
V = "1.2.3"
RULES = json.loads((HERE.parent / "crates/larch-setup/release/rules.json").read_text())


@contextlib.contextmanager
def server(handle):
    """A local HTTP server that every request() of the script goes to; yields the requests it saw."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length)
            seen.append((self.command, self.path))
            handle(self, len(seen), body)

        do_POST = do_DELETE = do_GET

        def log_message(self, *args):
            pass

    http_server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http_server.serve_forever, daemon=True).start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    real = urllib.request.Request

    def local(url, **kwargs):
        return real(f"http://127.0.0.1:{http_server.server_port}/" + url.split("://", 1)[1], **kwargs)

    try:
        with mock.patch.object(rm.urllib.request, "build_opener", lambda *a: opener), \
                mock.patch.object(rm.urllib.request, "Request", local), mock.patch.object(rm.time, "sleep"):
            yield seen
    finally:
        http_server.shutdown()
        http_server.server_close()


def answer(handler, status, body=b"", length=None):
    """Answer one request; a `length` above the body's cuts the answer short, as a lost connection does."""
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(body) if length is None else length))
    handler.end_headers()
    handler.wfile.write(body)


class Download(unittest.TestCase):
    ASSET = {"name": "larch-installer-x86_64-pc-windows-msvc.exe", "size": 1000, "url": f"https://api.github.com/repos/{rm.REPO}/releases/assets/1"}

    def fetch(self, handle):
        with tempfile.TemporaryDirectory() as temp, server(handle) as seen:
            path = pathlib.Path(temp) / "file"
            try:
                rm.download(self.ASSET, path, "t")
            finally:
                self.requests = len(seen)
            return path.read_bytes()

    def test_a_body_cut_short_is_fetched_again(self):
        whole = b"x" * 1000
        self.assertEqual(self.fetch(lambda h, n, _: answer(h, 200, whole if n > 1 else whole[:300], 1000)), whole)
        self.assertEqual(self.requests, 2)

    def test_a_body_that_stays_short_is_an_error(self):
        with self.assertRaisesRegex(ConnectionError, "300 of 1000"):
            self.fetch(lambda h, n, _: answer(h, 200, b"x" * 300, 1000))
        self.assertEqual(self.requests, 4)


class Draft(unittest.TestCase):
    """assemble() with fake archives: the checks between the audited packages and the upload."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dist = pathlib.Path(temp.name) / "dist"
        (self.dist / "reports").mkdir(parents=True)
        self.files = {}
        for target, flavours in RULES["flavours"].items():
            suffix = ".exe" if "windows" in target else ""
            for flavour in flavours:
                for component in ("cli", "app"):
                    self.archive(f"{component}-{target}-{flavour}-{V}.tar.zst")
                for runtime in ["cuda"] if flavour == "cuda" else ["rocm-" + g for g in RULES["hip_targets"]] if flavour == "hip" else []:
                    self.archive(f"{runtime}-{target}-{flavour}-{V}.tar.zst")
                    (self.dist / f"{runtime}-{target}-{flavour}-{V}.provenance.json").write_text("[]")
            inside = []
            for name in ("larch-setup", "larch-installer"):
                body = (name + target).encode()
                if name == "larch-setup" or "apple" not in target:
                    (self.dist / (name + "-" + target + suffix)).write_bytes(body)
                    inside.append((name + suffix, hashlib.sha256(body).hexdigest(), len(body)))
            self.archive(f"setup-{target}-cpu-{V}.tar.zst", inside)
        self.report()

    def archive(self, name, files=()):
        (self.dist / name).write_bytes(name.encode())
        self.files[name] = list(files)

    def report(self, **changed):
        packages = {p.name: rm.sha(p) for p in self.dist.glob("*.tar.zst")} | changed
        (self.dist / "reports/audit-Linux.json").write_text(json.dumps({"packages": packages, "features": ["a"], "floors": RULES["floors"]}))

    def assemble(self):
        """Run the draft job's step; returns the names it uploaded."""
        sent = []
        args = argparse.Namespace(version=V, channel="stable", archives=self.dist, output=self.dist / "manifest.json", audit=False,
                                  report=None, reports=self.dist / "reports", upload=True)
        with mock.patch.dict(os.environ, {"RELEASES_WRITE": "t"}), mock.patch.object(rm, "open_draft", lambda *a: {"assets": []}), \
                mock.patch.object(rm, "upload", lambda release, path, token: sent.append(path.name)), \
                mock.patch.object(rm, "inventory", lambda path: self.files[path.name]):
            rm.assemble(args)
        return sent

    def test_a_complete_set_uploads_the_manifest_and_every_file(self):
        sent = self.assemble()
        self.assertEqual(sent[0], "manifest.json")
        self.assertIn("larch-installer-x86_64-pc-windows-msvc.exe", sent)

    def test_an_installer_that_is_not_the_audited_packages_copy_is_refused(self):
        for target in ("x86_64-pc-windows-msvc.exe", "x86_64-unknown-linux-gnu"):
            raw = self.dist / ("larch-installer-" + target)
            whole = raw.read_bytes()
            raw.write_bytes(whole[:5])
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "installer window differs"):
                self.assemble()
            raw.unlink()
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "missing installer window"):
                self.assemble()
            raw.write_bytes(whole)


if __name__ == "__main__":
    unittest.main()
