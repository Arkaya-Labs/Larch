"""Tests for scripts/release-manifest.py's dev CI gate: python3 -m unittest scripts/test_release_manifest.py -v"""

import contextlib
import importlib.util
import io
import json
import pathlib
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("release_manifest", HERE / "release-manifest.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)

TAG_SHA = "a" * 40
OLD_SHA = "b" * 40


def run(number, sha=TAG_SHA, status="completed", conclusion="success"):
    return {"id": 100 + number, "run_number": number, "head_sha": sha, "status": status, "conclusion": conclusion,
            "html_url": f"https://github.com/x/actions/runs/{number}"}


class FakeApi:
    """The few GitHub API reads dev_ci makes: the tag, compares and push runs per workflow."""

    def __init__(self, on_dev=True, runs=None, green=None, compares=None):
        self.on_dev = on_dev
        # Runs on the tag's commit, by workflow file; every workflow has one green run by default.
        self.runs = runs if runs is not None else {w: [run(1)] for w in rm.DEV_CI}
        self.green = green or {}
        self.compares = compares or {}

    def __call__(self, path, token):
        if path == "commits/v1.2.3":
            return {"sha": TAG_SHA}
        if path == f"compare/{TAG_SHA}...dev":
            return {"status": "ahead" if self.on_dev else "diverged"}
        if path.startswith("compare/"):
            return self.compares[path]
        workflow = path.split("/")[2]
        if "status=success" in path:
            return {"workflow_runs": self.green.get(workflow, [])}
        return {"workflow_runs": self.runs.get(workflow, [])}


class DevCiTest(unittest.TestCase):
    def test_green_runs_on_the_tag_commit_pass(self):
        lines = rm.dev_ci("1.2.3", "t", FakeApi())
        self.assertEqual(len(lines), len(rm.DEV_CI))

    def test_a_tag_off_dev_is_refused(self):
        with self.assertRaisesRegex(ValueError, "not on dev"):
            rm.dev_ci("1.2.3", "t", FakeApi(on_dev=False))

    def test_a_failed_run_is_refused(self):
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["macos.yml"] = [run(4, conclusion="failure")]
        with self.assertRaisesRegex(ValueError, "macos.yml is failure"):
            rm.dev_ci("1.2.3", "t", FakeApi(runs=runs))

    def test_the_newest_run_decides(self):
        # A failed run re-run green later is a new attempt of the same run; a second, newer run wins.
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["ci.yml"] = [run(5, conclusion="failure"), run(6)]
        rm.dev_ci("1.2.3", "t", FakeApi(runs=runs))
        runs["ci.yml"] = [run(7, conclusion="cancelled"), run(6)]
        with self.assertRaisesRegex(ValueError, "ci.yml was cancelled .*gh run rerun 107"):
            rm.dev_ci("1.2.3", "t", FakeApi(runs=runs))

    def test_a_running_workflow_names_the_resume_command(self):
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["backend-builds.yml"] = [run(2, status="in_progress", conclusion=None)]
        with self.assertRaisesRegex(ValueError, "from=draft"):
            rm.dev_ci("1.2.3", "t", FakeApi(runs=runs))

    def test_a_docs_only_commit_uses_the_last_green_run_before_it(self):
        runs = {"ci.yml": [run(1)]}
        green = {w: [run(1, sha=OLD_SHA)] for w in ("macos.yml", "backend-builds.yml")}
        docs = {"status": "ahead", "files": [{"filename": "README.md"}, {"filename": "docs/install.md"}]}
        lines = rm.dev_ci("1.2.3", "t", FakeApi(runs=runs, green=green, compares={f"compare/{OLD_SHA}...{TAG_SHA}": docs}))
        self.assertIn("only docs changed", lines[1])

    def test_code_changed_since_the_last_green_run_is_refused(self):
        runs = {"ci.yml": [run(1)]}
        green = {w: [run(1, sha=OLD_SHA)] for w in ("macos.yml", "backend-builds.yml")}
        code = {"status": "ahead", "files": [{"filename": "README.md"}, {"filename": "crates/larch/src/main.rs"}]}
        with self.assertRaisesRegex(ValueError, "no green push run"):
            rm.dev_ci("1.2.3", "t", FakeApi(runs=runs, green=green, compares={f"compare/{OLD_SHA}...{TAG_SHA}": code}))

    def test_a_file_moved_out_of_docs_is_code(self):
        runs = {"ci.yml": [run(1)]}
        green = {w: [run(1, sha=OLD_SHA)] for w in ("macos.yml", "backend-builds.yml")}
        moved = {"status": "ahead", "files": [{"filename": "docs/build.rs", "previous_filename": "crates/larch/build.rs"}]}
        with self.assertRaisesRegex(ValueError, "no green push run"):
            rm.dev_ci("1.2.3", "t", FakeApi(runs=runs, green=green, compares={f"compare/{OLD_SHA}...{TAG_SHA}": moved}))

    def test_waits_for_a_running_workflow_then_passes(self):
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["backend-builds.yml"] = [run(2, status="in_progress", conclusion=None)]
        fake, slept = FakeApi(runs=runs), []

        def sleep(seconds):
            slept.append(seconds)
            runs["backend-builds.yml"] = [run(2)]
        lines = rm.wait_dev_ci("1.2.3", "t", 60, fake, sleep)
        self.assertEqual((len(slept), len(lines)), (1, len(rm.DEV_CI)))

    def test_a_failure_does_not_wait(self):
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["ci.yml"] = [run(2, conclusion="failure")]
        with self.assertRaisesRegex(ValueError, "fix dev"):
            rm.wait_dev_ci("1.2.3", "t", 60, FakeApi(runs=runs), lambda s: self.fail("slept"))

    def test_the_wait_runs_out(self):
        runs = {w: [run(1)] for w in rm.DEV_CI}
        runs["ci.yml"] = [run(2, status="queued", conclusion=None)]
        with self.assertRaises(rm.Pending):
            rm.wait_dev_ci("1.2.3", "t", 0, FakeApi(runs=runs), lambda s: self.fail("slept"))


class UploadTest(unittest.TestCase):
    """upload() retries a 5xx, removing the partial asset the failed try left."""

    def test_a_server_error_retries_after_removing_the_partial_asset(self):
        release = {"tag_name": "v1.2.3", "upload_url": "https://uploads.example/assets{?name}", "assets": []}
        posts, deletes = [], []

        def request(url, **kwargs):
            posts.append(url)
            if len(posts) == 1:
                raise urllib.error.HTTPError(url, 502, "bad gateway", {}, None)
            return contextlib.nullcontext(io.BytesIO(json.dumps({"name": "a.tar.zst"}).encode()))

        def api(path, token, body=None, method=None):
            deletes.append(path)
            if path.endswith("/9"):  # removed by someone else meanwhile
                raise urllib.error.HTTPError(path, 404, "not found", {}, None)

        partial = dict(release, assets=[{"name": "a.tar.zst", "id": 8}, {"name": "a.tar.zst", "id": 9}])
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "a.tar.zst"
            path.write_bytes(b"x")
            with mock.patch.object(rm, "request", request), mock.patch.object(rm, "api", api), \
                    mock.patch.object(rm, "release_by_tag", lambda tag, token: partial), mock.patch.object(rm.time, "sleep"):
                self.assertEqual(rm.upload(release, path, "t"), {"name": "a.tar.zst"})
        self.assertEqual((len(posts), deletes), (2, ["releases/assets/8", "releases/assets/9"]))

    def test_a_client_error_is_not_retried(self):
        release = {"tag_name": "v1.2.3", "upload_url": "https://uploads.example/assets{?name}", "assets": []}

        def request(url, **kwargs):
            raise urllib.error.HTTPError(url, 422, "unprocessable", {}, None)
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "a.tar.zst"
            path.write_bytes(b"x")
            with mock.patch.object(rm, "request", request), mock.patch.object(rm.time, "sleep") as sleep:
                with self.assertRaises(urllib.error.HTTPError):
                    rm.upload(release, path, "t")
            sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
