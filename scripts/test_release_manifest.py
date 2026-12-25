"""Tests for scripts/release-manifest.py: python3 -m unittest scripts/test_release_manifest.py -v"""

import argparse
import contextlib
import hashlib
import http.server
import importlib.util
import json
import os
import pathlib
import re
import tempfile
import textwrap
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


class Redist(unittest.TestCase):
    def fetch(self, bodies):
        """Unpack a component whose n-th download answers `bodies(n, whole)`; returns the file inside."""
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            (temp / "lib.txt").write_bytes(b"library")
            with rm.tarfile.open(temp / "a.tar.gz", "w:gz") as archive:
                archive.add(temp / "lib.txt", arcname="lib.txt")
            whole = (temp / "a.tar.gz").read_bytes()
            index = {"libx": {"linux-x86_64": {"relative_path": "libx/a.tar.gz", "sha256": hashlib.sha256(whole).hexdigest()}}}
            tries = {"index": 0, "file": 0}

            def handle(handler, _, body):
                kind = "index" if handler.path.endswith(".json") else "file"
                tries[kind] += 1
                if kind == "file":
                    return answer(handler, 200, bodies(tries[kind], whole), len(whole))
                answer(handler, *(502, b"") if tries[kind] == 1 else (200, json.dumps(index).encode()))

            with server(handle):
                rm.redist(("libx",), "x86_64-unknown-linux-gnu", temp / "prefix")
            return (temp / "prefix/lib.txt").read_bytes()

    def test_nvidias_index_and_archives_survive_an_error_and_a_cut_connection(self):
        self.assertEqual(self.fetch(lambda n, whole: whole if n > 1 else whole[:20]), b"library")

    def test_an_archive_with_other_bytes_is_refused(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self.fetch(lambda n, whole: bytes(len(whole)))


class Upload(unittest.TestCase):
    """upload() against a release API that keeps its assets as GitHub does."""

    def upload(self, fail, assets=(("a.zst", "uploaded"),)):
        """Upload a.zst with `fail(method, n, assets)` answering the n-th request of a method first when it
        returns a status; returns the release's assets and every request."""
        held = {i: name_state for i, name_state in enumerate(assets, 1)}
        release = {"id": 7, "upload_url": f"https://uploads.github.com/repos/{rm.REPO}/releases/7/assets{{?name}}",
                   "assets": [{"id": i, "name": n, "state": s} for i, (n, s) in held.items()]}
        counts = {}

        def handle(handler, _, body):
            method, number = handler.command, counts.setdefault(handler.command, 0) + 1
            counts[method] = number
            status = fail(method, number, held)
            if status:
                return answer(handler, status)
            if method == "GET":
                return answer(handler, 200, json.dumps({"assets": [{"id": i, "name": n, "state": s} for i, (n, s) in held.items()]}).encode())
            if method == "DELETE":
                return answer(handler, 204 if held.pop(int(handler.path.split("/")[-1]), None) else 404)
            if any(name == "a.zst" for name, _ in held.values()):
                return answer(handler, 422)
            held[max(held, default=0) + 10] = ("a.zst", "uploaded")
            self.sent = body
            answer(handler, 201, b"{}")

        with tempfile.TemporaryDirectory() as temp, server(handle) as seen:
            path = pathlib.Path(temp) / "a.zst"
            path.write_bytes(b"new bytes")
            rm.upload(release, path, "t")
        return sorted(held.values()), [method for method, _ in seen]

    def test_a_failed_post_is_repeated_over_the_half_uploaded_asset_it_left(self):
        def fail(method, number, held):
            if method == "POST" and number == 1:
                held[99] = ("a.zst", "starter")
                return 502
        held, requests = self.upload(fail)
        self.assertEqual((held, self.sent), ([("a.zst", "uploaded")], b"new bytes"))
        self.assertEqual(requests, ["DELETE", "POST", "GET", "DELETE", "POST"])

    def test_a_delete_that_succeeded_but_answered_an_error_is_not_fatal(self):
        def fail(method, number, held):
            if method == "DELETE" and number == 1:
                held.clear()
                return 502
        self.assertEqual(self.upload(fail)[0], [("a.zst", "uploaded")])
        # The old file can also be gone before the first try, as when two attempts of a job overlap.
        self.assertEqual(self.upload(lambda method, number, held: held.clear() if method == "DELETE" else None)[0], [("a.zst", "uploaded")])

    def test_an_asset_the_release_did_not_list_yet_is_replaced(self):
        def fail(method, number, held):
            if method == "POST" and number == 1:
                held[99] = ("a.zst", "starter")
        self.assertEqual(self.upload(fail, assets=())[0], [("a.zst", "uploaded")])

    def test_a_refused_token_is_not_retried(self):
        with self.assertRaisesRegex(rm.urllib.error.HTTPError, "403"):
            self.upload(lambda method, number, held: 403 if method == "POST" else None)


class VersionOrder(unittest.TestCase):
    def test_versions_sort_as_semver_does(self):
        order = ["0.1.9", "0.1.10-1", "0.1.10-2", "0.1.10-10", "0.1.10-rc", "0.1.10-rc.2", "0.1.10-rc.10", "0.1.10", "0.2.0", "1.0.0"]
        self.assertEqual(sorted(reversed(order), key=rm.version_order), order)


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


class Workflow(unittest.TestCase):
    """release.yml read as text (the standard library has no YAML reader): what its stages wait for and build."""
    TEXT = (HERE.parent / ".github/workflows/release.yml").read_text()
    JOBS = dict(re.findall(r"(?m)^  (\w+):\n((?:(?:    .*|  #.*)?\n)+)", TEXT.split("\njobs:\n")[1]))

    def test_no_stage_runs_after_a_cancelled_job_of_any_earlier_stage(self):
        order = ["version", "cpu", "setup", "backends", "metal", "runtimes", "audit", "draft"]
        self.assertEqual(sorted(self.JOBS), sorted(order))
        for stage in ("runtimes", "audit", "draft"):
            with self.subTest(stage=stage):
                needs = re.search(r"(?m)^    needs: \[(.*)\]$", self.JOBS[stage])[1].split(", ")
                self.assertEqual(sorted(needs), sorted(order[:order.index(stage)]))
                self.assertIn("!contains(needs.*.result, 'cancelled')", re.search(r"(?m)^    if: (.*)$", self.JOBS[stage])[1])


    def outputs(self, flavours):
        """Run the version job's own script on a rules.json that declares `flavours`; returns its outputs."""
        script = textwrap.dedent(re.search(r"(?s)python3 - <<'PY'\n(.*?)\n *PY\n", self.TEXT)[1])
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            (root / "scripts").mkdir()
            (root / "scripts/release-manifest.py").write_bytes((HERE / "release-manifest.py").read_bytes())
            (root / "crates/larch-setup/release").mkdir(parents=True)
            (root / "crates/larch-setup/release/rules.json").write_text(json.dumps(RULES | {"flavours": flavours}))
            env = dict(os.environ, GITHUB_REPOSITORY=rm.REPO, RELEASE_TAG="v" + V, GITHUB_OUTPUT=str(root / "out"), PYTHONDONTWRITEBYTECODE="1")
            rm.run(rm.sys.executable, "-c", script, cwd=root, env=env)
            return dict(line.split("=", 1) for line in (root / "out").read_text().splitlines())

    def test_a_release_builds_only_the_gpu_flavours_rules_json_declares(self):
        builds = (HERE.parent / ".github/workflows/backend-builds.yml").read_text()
        both = {"x86_64-unknown-linux-gnu": ["cpu", "cuda", "hip"], "x86_64-pc-windows-msvc": ["cpu", "cuda"]}
        for name, target, flavour in (("hip_linux", "x86_64-unknown-linux-gnu", "hip"), ("cuda_linux", "x86_64-unknown-linux-gnu", "cuda"),
                                      ("cuda_windows", "x86_64-pc-windows-msvc", "cuda")):
            with self.subTest(name=name):
                self.assertEqual(self.outputs(both)[name], "true")
                without = both | {target: [f for f in both[target] if f != flavour]}
                found = self.outputs(without)
                self.assertEqual((found[name], found["backends"]), ("false", "true"))
                # The answer reaches the job that builds it.
                self.assertIn(f"      {name}: ${{{{ needs.version.outputs.{name} == 'true' }}}}\n", self.JOBS["backends"])
                self.assertIn(f"  {name.replace('_', '-')}:\n    needs: scope\n    if: needs.scope.outputs.run == 'true' && (!inputs.release || inputs.{name})\n", builds)


if __name__ == "__main__":
    unittest.main()
