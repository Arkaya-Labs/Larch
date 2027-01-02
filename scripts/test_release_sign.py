"""Tests for scripts/release-sign: python3 -m unittest scripts/test_release_sign.py -v"""

import argparse
import base64
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
# release-sign has no .py extension, so the default finders would not recognise it.
loader = importlib.machinery.SourceFileLoader("release_sign", str(HERE / "release-sign"))
rs = importlib.util.module_from_spec(importlib.util.spec_from_loader("release_sign", loader))
loader.exec_module(rs)
r = rs.r
V = "1.2.3"


def url(name):
    return f"https://github.com/{r.REPO}/releases/download/v{V}/{name}"


class FakeGitHub:
    """larch-releases as the release API serves it: the by-tag lookup never returns a draft."""

    def __init__(self, flavours=None):
        # The default builds every target, as rules.json declares when all platforms ship.
        flavours = flavours or {"x86_64-unknown-linux-gnu": ["cpu", "cuda"], "x86_64-pc-windows-msvc": ["cpu"],
                                "aarch64-apple-darwin": ["cpu"]}
        self.blobs, self.inventory, self.channels, self.ref, self.next = {}, {}, {}, None, 1
        self.local_tag = "tagged"
        self.release = {"id": 7, "tag_name": "v" + V, "draft": True, "prerelease": False, "assets": [],
                        "upload_url": "https://uploads.github.com/repos/x/releases/7/assets{?name}"}
        components = {"cli": {}, "setup": {}}
        for target, built in flavours.items():
            for flavour in built:
                name = f"cli-{target}-{flavour}-{V}.tar.zst"
                components["cli"][target + "-" + flavour] = self.archive(name, b"cli " + target.encode() + flavour.encode(), [])
        for target in flavours:
            exe = "larch-setup" + (".exe" if "windows" in target else "")
            body = b"setup " + target.encode()
            self.add("larch-setup-" + target + (".exe" if "windows" in target else ""), body)
            # Setup's package also carries the installer window, for the uninstall entry and launchers.
            window = b"window " + target.encode()
            files = [[exe, hashlib.sha256(body).hexdigest(), len(body)],
                     [exe.replace("setup", "installer"), hashlib.sha256(window).hexdigest(), len(window)]]
            if "apple" in target:
                # On macOS the window is a bundle, and the disk image holds the same bundle.
                files[1:] = [[rs.MAC_SETUP + "/Contents/Info.plist", "1" * 64, 2],
                             [rs.MAC_SETUP + "/Contents/MacOS/larch-installer", "2" * 64, 3]]
                self.image = [list(f) for f in files[1:]]
                self.add("larch-installer-" + target + ".dmg", b"disk image")
            else:
                self.add(exe.replace("setup", "installer-" + target), window)
            components["setup"][target + "-cpu"] = self.archive(f"setup-{target}-cpu-{V}.tar.zst", b"pack " + body, files)
        manifest = {"schema": 1, "version": V, "channel": "stable", "components": components, "runtimes": {},
                    "flavours": flavours, "gated": []}
        self.add("manifest.json", json.dumps(manifest).encode())

    def add(self, name, body, state="uploaded"):
        self.release["assets"] = [a for a in self.release["assets"] if a["name"] != name]
        self.release["assets"].append({"name": name, "id": self.next, "url": f"https://api.github.com/repos/{r.REPO}/releases/assets/{self.next}", "state": state, "size": len(body)})
        self.blobs[self.next] = body
        self.next += 1

    def archive(self, name, body, files):
        self.add(name, body)
        self.inventory[name] = files
        return {"url": url(name), "sha256": hashlib.sha256(body).hexdigest(), "size": len(body), "files": files}

    def asset(self, name):
        return self.blobs[next(a["id"] for a in self.release["assets"] if a["name"] == name)]

    def api(self, path, token, body=None, method=None):
        if path.startswith("releases?"):
            return [self.release] if path.endswith("page=1") else []
        if path.startswith("releases/tags/"):
            if self.release["draft"]:
                raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
            return self.release
        if path.startswith("releases/assets/") and method == "DELETE":
            self.release["assets"] = [a for a in self.release["assets"] if str(a["id"]) != path.split("/")[-1]]
            return None
        if path == "commits/v" + V:
            return {"sha": "tagged"}
        if path == "releases/7" and method == "PATCH":
            self.release.update(body)
            return self.release
        if path.startswith("contents/") and path.endswith(".json?ref=channels"):
            name = path.removeprefix("contents/").removesuffix("?ref=channels")
            if name not in self.channels:
                raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
            return {"content": base64.encodebytes(self.channels[name].encode()).decode()}
        if path == "git/ref/heads/channels":
            if not self.ref:
                raise urllib.error.HTTPError(path, 404, "Not Found", {}, None)
            return {"object": {"sha": self.ref}}
        if path.startswith("git/commits/"):
            return {"tree": {"sha": "base"}}
        if path == "git/trees":
            self.channels.update({e["path"]: e["content"] for e in body["tree"]})
            return {"sha": "tree"}
        if path == "git/commits":
            return {"sha": "commit" + str(len(self.channels))}
        if path in ("git/refs", "git/refs/heads/channels"):
            self.ref = body["sha"]
            return {}
        raise AssertionError("unexpected API call " + path)


def gate_record(path, confirmed):
    path.write_text("\n".join(["version=" + V, "channel=stable", ""] + [
        "- [" + ("x" if name in confirmed else " ") + "] " + name + ": " + label for name, label in rs.GATES.items()]) + "\n")
    return path


def signing(gh):
    """Every remote call and the key go through the fake; the bytes and records stay real."""
    stack = contextlib.ExitStack()
    stack.enter_context(mock.patch.dict(os.environ, {"RELEASES_WRITE": "t"}))
    stack.enter_context(mock.patch.object(r, "api", gh.api))
    stack.enter_context(mock.patch.object(r, "upload", lambda release, path, token: gh.add(path.name, path.read_bytes())))
    stack.enter_context(mock.patch.object(r, "inventory", lambda path: gh.inventory[path.name]))
    stack.enter_context(mock.patch.object(rs, "download", lambda asset, path, token: path.write_bytes(gh.blobs[asset["id"]])))
    stack.enter_context(mock.patch.object(rs, "compiled_keys", lambda: ["PRIMARY", "BACKUP"]))
    stack.enter_context(mock.patch.object(rs, "disk_image", lambda path: gh.image))
    stack.enter_context(mock.patch.object(rs, "sign", lambda path, key, comment, primary: pathlib.Path(str(path) + ".minisig").write_text(comment)))
    # The fake version has no tag: the checkout's scripts stand in for the tag's.
    stack.enter_context(mock.patch.object(rs, "local_tag", lambda version: gh.local_tag))
    stack.enter_context(mock.patch.object(rs, "installers", lambda version, temp: [r.ROOT / "scripts" / n for n in rs.INSTALLERS]))
    return stack


class MacOnly(unittest.TestCase):
    def test_a_release_that_builds_only_macos_needs_only_the_macos_gates_and_says_the_rest_are_coming(self):
        gh = FakeGitHub({"aarch64-apple-darwin": ["cpu", "metal"]})
        with tempfile.TemporaryDirectory() as temp, signing(gh):
            temp = pathlib.Path(temp)
            key = temp / "primary.key"
            key.write_text("secret")
            args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=None, secret_key=key)
            rs.candidate(args)
            pointer = json.loads(gh.channels["candidate.json"])
            self.assertEqual(list(pointer["setup"]), ["aarch64-apple-darwin"])

            args.gate_record = gate_record(temp / "missing.md", {"cpu-m8", "metal-m5", "gpu-update-open-app"})
            with self.assertRaisesRegex(ValueError, "clean-machine gate"):
                rs.publish(args)
            args.gate_record = gate_record(temp / "gates.md", {"cpu-m8", "metal-m5", "gpu-update-open-app", "clean-macos"})
            rs.publish(args)
            self.assertEqual(json.loads(gh.asset("manifest.json"))["gated"], ["cpu", "metal"])
            self.assertEqual(list(json.loads(gh.channels["stable.json"])["setup"]), ["aarch64-apple-darwin"])
            body = gh.release["body"]
            self.assertIn("macOS (Apple silicon):", body)
            self.assertIn("install.sh | bash", body)
            self.assertNotIn("install.ps1 | iex", body)
            self.assertIn("Linux and Windows builds are coming soon", body)
            sums = dict(reversed(line.split("  ")) for line in gh.asset("SHA256SUMS").decode().splitlines())
            self.assertIn("larch-setup-aarch64-apple-darwin", sums)
            self.assertNotIn("larch-setup-x86_64-pc-windows-msvc.exe", sums)
            # The Mac download is listed, and the page links it with the Gatekeeper step.
            dmg = "larch-installer-aarch64-apple-darwin.dmg"
            self.assertEqual(sums[dmg], hashlib.sha256(gh.asset(dmg)).hexdigest())
            self.assertIn(url(dmg), body)
            self.assertIn("Open Anyway", body)

    def test_cuda_ships_on_the_5070_ti_gate_alone(self):
        targets = ["x86_64-pc-windows-msvc"]
        base = {"cpu-m8", "clean-windows", "gpu-update-open-app"}
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=gate_record(temp / "a.md", base | {"cuda-5070ti"}))
            self.assertEqual(rs.gates(args, targets)[1], ["cpu", "cuda"])
            args.gate_record = gate_record(temp / "b.md", base | {"cuda-4060", "cuda-3050"})
            self.assertEqual(rs.gates(args, targets)[1], ["cpu"])

    def test_a_disk_image_that_differs_from_the_setup_package_is_refused_before_signing(self):
        gh = FakeGitHub({"aarch64-apple-darwin": ["cpu", "metal"]})
        gh.image = gh.image[:1] + [[rs.MAC_SETUP + "/Contents/MacOS/larch-installer", "3" * 64, 3]]
        with tempfile.TemporaryDirectory() as temp, signing(gh):
            key = pathlib.Path(temp) / "primary.key"
            key.write_text("secret")
            args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=None, secret_key=key)
            with self.assertRaisesRegex(ValueError, "disk image differs"):
                rs.candidate(args)
            self.assertNotIn("candidate.json", gh.channels)


class Shipped(unittest.TestCase):
    def test_an_installer_window_that_differs_from_the_setup_package_is_refused_before_signing(self):
        for target in ("x86_64-pc-windows-msvc.exe", "x86_64-unknown-linux-gnu"):
            gh = FakeGitHub()
            gh.add("larch-installer-" + target, b"cut")
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temp, signing(gh):
                key = pathlib.Path(temp) / "primary.key"
                key.write_text("secret")
                args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=None, secret_key=key)
                with self.assertRaisesRegex(ValueError, "installer window differs"):
                    rs.candidate(args)
                self.assertNotIn("candidate.json", gh.channels)

    def test_the_install_scripts_are_the_tags_not_the_checkouts(self):
        with tempfile.TemporaryDirectory() as temp:
            root, out = pathlib.Path(temp) / "checkout", pathlib.Path(temp) / "out"
            (root / "scripts").mkdir(parents=True)
            out.mkdir()

            def git(*args):
                r.run("git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false",
                      "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false", *args)

            git("init", "-q")
            for name in rs.INSTALLERS:
                (root / "scripts" / name).write_bytes(b"tagged\r\n")
            git("add", ".")
            git("commit", "-q", "-m", "tagged")
            git("tag", "v" + V)
            for name in rs.INSTALLERS:
                (root / "scripts" / name).write_bytes(b"edited after the tag\n")
            with mock.patch.object(r, "ROOT", root):
                self.assertEqual([p.read_bytes() for p in rs.installers(V, out)], [b"tagged\r\n"] * 2)
                with self.assertRaises(rs.subprocess.CalledProcessError):
                    rs.installers("9.9.9", out)
                commit = r.output("git", "-C", str(root), "rev-parse", "HEAD").strip()
                self.assertEqual((rs.local_tag(V), rs.local_tag("9.9.9")), (commit, None))

    def test_a_local_tag_that_is_not_githubs_is_refused_before_signing(self):
        # `git fetch --tags` keeps the old one after a tag was moved, and with it the old install scripts.
        for old in ("elsewhere", None):
            gh = FakeGitHub()
            gh.local_tag = old
            with self.subTest(old=old), tempfile.TemporaryDirectory() as temp, signing(gh):
                key = pathlib.Path(temp) / "primary.key"
                key.write_text("secret")
                record = gate_record(pathlib.Path(temp) / "gates.md", {"cpu-m8", "clean-windows", "clean-linux", "clean-macos"})
                args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=record, secret_key=key)
                for command in (rs.candidate, rs.publish):
                    with self.assertRaisesRegex(ValueError, "git fetch --force origin refs/tags/v1.2.3"):
                        command(args)
                self.assertEqual((gh.channels, gh.release["draft"]), ({}, True))

    def test_a_file_that_differs_from_the_manifest_is_refused_before_signing(self):
        archive = f"cli-x86_64-unknown-linux-gnu-cpu-{V}.tar.zst"
        for name, change, message in ((archive, lambda gh: gh.add(archive, b"other"), "SHA-256 or size mismatch"),
                                      (archive, lambda gh: gh.inventory.update({archive: [["extra", "0" * 64, 1]]}), "inventory differs"),
                                      ("larch-setup", lambda gh: gh.add("larch-setup-x86_64-unknown-linux-gnu", b"other"), "bootstrap executable differs")):
            gh = FakeGitHub()
            change(gh)
            with self.subTest(message=message), tempfile.TemporaryDirectory() as temp, signing(gh):
                key = pathlib.Path(temp) / "primary.key"
                key.write_text("secret")
                args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=None, secret_key=key)
                with self.assertRaisesRegex(ValueError, message):
                    rs.candidate(args)
                self.assertEqual((gh.channels, gh.release["draft"]), ({}, True))


class Gates(unittest.TestCase):
    BASE = {"cpu-m8", "clean-linux"}

    def allowed(self, confirmed, edit=lambda text: text):
        with tempfile.TemporaryDirectory() as temp:
            path = gate_record(pathlib.Path(temp) / "gates.md", confirmed)
            path.write_text(edit(path.read_text()))
            return rs.gates(argparse.Namespace(version=V, channel="stable", gate_record=path), ["x86_64-unknown-linux-gnu"])[1]

    def test_the_cpu_chat_and_the_clean_machine_gate_are_mandatory(self):
        self.assertEqual(self.allowed(self.BASE), ["cpu"])
        for gate in self.BASE:
            with self.subTest(gate=gate), self.assertRaisesRegex(ValueError, "must pass before publication"):
                self.allowed(self.BASE - {gate})

    def test_a_gpu_flavour_needs_the_update_with_the_app_open(self):
        with self.assertRaisesRegex(ValueError, "update-with-app-open"):
            self.allowed(self.BASE | {"cuda-5070ti"})

    def test_a_record_of_another_release_or_an_edited_one_is_refused(self):
        for old, new, message in (("version=" + V, "version=1.2.2", "version or channel differs"), ("channel=stable", "channel=beta", "version or channel differs"),
                                  ("- [ ] metal-m5", "- [ ] metal-m6", "unrecognized content"), ("- [x] cpu-m8: one CPU chat on m8\n", "", "exactly one recorded answer")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                self.allowed(self.BASE, lambda text: text.replace(old, new))


class CompiledKeys(unittest.TestCase):
    def test_a_test_key_or_one_key_twice_is_refused(self):
        source = (HERE.parent / "crates/larch-setup/src/keys.rs").read_text()
        keys = rs.compiled_keys()
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "crates/larch-setup/src/keys.rs"
            path.parent.mkdir(parents=True)
            with mock.patch.object(r, "ROOT", pathlib.Path(temp)):
                path.write_text(source.replace(keys[1], keys[0]))
                with self.assertRaisesRegex(ValueError, "must be distinct"):
                    rs.compiled_keys()
                path.write_text(source.replace('pub const BACKUP: &str = "', 'pub const BACKUP: &str = "TEST ONLY '))
                with self.assertRaisesRegex(ValueError, "TEST ONLY"):
                    rs.compiled_keys()


def mac_image(root):
    """A disk image root as a clean build mounts it: the bundle, an executable installer, volume metadata."""
    program = root / rs.MAC_SETUP / "Contents/MacOS/larch-installer"
    program.parent.mkdir(parents=True)
    program.write_bytes(b"installer")
    program.chmod(0o755)
    (root / rs.MAC_SETUP / "Contents/Info.plist").write_bytes(b"plist")
    (root / ".fseventsd").mkdir()
    (root / ".fseventsd/fseventsd-uuid").write_bytes(b"id")
    return program


class MacDiskImage(unittest.TestCase):
    def test_a_clean_image_lists_only_its_bundle_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            mac_image(root)
            self.assertEqual([f[0] for f in rs.image_files(root)],
                             [rs.MAC_SETUP + "/Contents/Info.plist", rs.MAC_SETUP + "/Contents/MacOS/larch-installer"])

    def test_an_installer_without_its_execute_bit_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            mac_image(pathlib.Path(temp)).chmod(0o644)
            with self.assertRaisesRegex(ValueError, "not an executable"):
                rs.image_files(pathlib.Path(temp))

    def test_anything_else_at_the_root_is_refused_hidden_or_not(self):
        for extra in (".hidden", "Read me", ".fseventsd/run.sh"):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as temp:
                root = pathlib.Path(temp)
                mac_image(root)
                (root / extra).write_bytes(b"x")
                if extra.endswith(".sh"):
                    (root / extra).chmod(0o755)
                with self.assertRaisesRegex(ValueError, "something other than"):
                    rs.image_files(root)

    def test_a_bundle_that_is_a_symlink_is_refused(self):
        with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryDirectory() as elsewhere:
            mac_image(pathlib.Path(elsewhere))
            (pathlib.Path(temp) / rs.MAC_SETUP).symlink_to(pathlib.Path(elsewhere) / rs.MAC_SETUP)
            with self.assertRaisesRegex(ValueError, "something other than"):
                rs.image_files(pathlib.Path(temp))


class CandidateThenPublish(unittest.TestCase):
    def test_candidate_signs_every_built_flavour_then_publish_promotes_the_same_bytes_with_only_gated_ones(self):
        gh = FakeGitHub()
        with tempfile.TemporaryDirectory() as temp, signing(gh):
            temp = pathlib.Path(temp)
            key = temp / "primary.key"
            key.write_text("secret")
            args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, gate_record=None, secret_key=key)

            rs.candidate(args)
            self.assertEqual((gh.release["draft"], gh.release["prerelease"]), (False, True))
            signed = json.loads(gh.asset("manifest-candidate.json"))
            self.assertEqual((signed["channel"], signed["gated"]), ("candidate", ["cpu", "cuda"]))
            self.assertEqual(gh.asset("manifest-candidate.json.minisig"), ("version=" + V + " channel=candidate").encode())
            pointer = json.loads(gh.channels["candidate.json"])
            self.assertEqual(pointer["manifest_url"], url("manifest-candidate.json"))
            self.assertEqual(pointer["manifest_sha256"], hashlib.sha256(gh.asset("manifest-candidate.json")).hexdigest())
            self.assertEqual(sorted(pointer["setup"]), sorted(r.TARGETS))
            self.assertEqual(json.loads(gh.asset("manifest.json"))["channel"], "stable")
            self.assertFalse(any(p.startswith("gates/") for p in gh.channels))

            confirmed = {"cpu-m8", "clean-windows", "clean-linux", "clean-macos"}
            record = temp / "gates.md"
            record.write_text("\n".join(["version=" + V, "channel=stable", ""] + [
                "- [" + ("x" if name in confirmed else " ") + "] " + name + ": " + label for name, label in rs.GATES.items()]) + "\n")
            args.gate_record = record
            rs.publish(args)
            self.assertEqual((gh.release["draft"], gh.release["prerelease"]), (False, False))
            final = json.loads(gh.asset("manifest.json"))
            self.assertEqual((final["channel"], final["gated"]), ("stable", ["cpu"]))
            pointer = json.loads(gh.channels["stable.json"])
            self.assertEqual(pointer["manifest_url"], url("manifest.json"))
            self.assertEqual(pointer["setup"], json.loads(gh.channels["candidate.json"])["setup"])
            self.assertEqual(gh.channels["gates/" + V + ".md"], record.read_text())
            # What a user reads and checks: install commands, the key, and a sum for every download.
            self.assertIn("install.sh | bash", gh.release["body"])
            self.assertIn("minisign -Vm SHA256SUMS -P PRIMARY && sha256sum -c SHA256SUMS", gh.release["body"])
            self.assertEqual(gh.asset("SHA256SUMS.minisig").decode(), gh.asset("manifest.json.minisig").decode())
            self.assertEqual(gh.asset("install.ps1"), (r.ROOT / "scripts/install.ps1").read_bytes())
            sums = dict(reversed(line.split("  ")) for line in gh.asset("SHA256SUMS").decode().splitlines())
            for name in ("manifest.json", "install.sh", "larch-setup-x86_64-pc-windows-msvc.exe", "larch-installer-x86_64-pc-windows-msvc.exe",
                         "larch-installer-x86_64-unknown-linux-gnu", "larch-installer-aarch64-apple-darwin.dmg", f"cli-x86_64-unknown-linux-gnu-cuda-{V}.tar.zst"):
                self.assertEqual(sums[name], hashlib.sha256(gh.asset(name)).hexdigest(), name)

            # Again, as after an answer that was lost: it is finished, and nothing is signed a second time.
            before = (dict(gh.channels), list(gh.release["assets"]))
            rs.publish(args)
            self.assertEqual((gh.channels, gh.release["assets"]), before)
            # Not finished: the public files are not the ones the channel names.
            gh.add("manifest.json", gh.asset("manifest.json") + b" ")
            with self.assertRaisesRegex(ValueError, "draft or a candidate"):
                rs.publish(args)


class CutOff(unittest.TestCase):
    """A publish or candidate that a server error stopped part way, then the same command again."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = pathlib.Path(temp.name)
        (self.temp / "primary.key").write_text("secret")
        self.args = argparse.Namespace(version=V, channel="stable", replace=False, allow_older=False, secret_key=self.temp / "primary.key",
                                       gate_record=gate_record(self.temp / "gates.md", {"cpu-m8", "clean-windows", "clean-linux", "clean-macos"}))
        self.gh = FakeGitHub()
        self.enterContext(signing(self.gh))

    def lose(self, name):
        """upload() that deletes the old `name` and then fails, as an answer lost on every try does."""
        def upload(release, path, token):
            if path.name == name:
                self.gh.release["assets"] = [a for a in self.gh.release["assets"] if a["name"] != name]
                raise urllib.error.HTTPError(name, 502, "Bad Gateway", {}, None)
            self.gh.add(path.name, path.read_bytes())
        return mock.patch.object(r, "upload", upload)

    def test_publish_finishes_after_any_of_its_uploads_failed(self):
        rs.candidate(self.args)
        for name in ("manifest.json", "manifest.json.minisig", "SHA256SUMS", "install.sh"):
            with self.subTest(name=name), self.lose(name), self.assertRaises(urllib.error.HTTPError):
                rs.publish(self.args)
        rs.publish(self.args)
        final = json.loads(self.gh.asset("manifest.json"))
        self.assertEqual((final["channel"], final["gated"]), ("stable", ["cpu"]))
        self.assertFalse(self.gh.release["prerelease"])

    def test_the_pointer_moves_only_once_the_release_is_public_and_a_re_run_finishes(self):
        def failing(step):
            def api(path, token, body=None, method=None):
                if path.startswith(step) and method in ("POST", "PATCH"):
                    raise urllib.error.HTTPError(path, 502, "Bad Gateway", {}, None)
                return self.gh.api(path, token, body, method)
            return mock.patch.object(r, "api", api)

        # The state each command leaves when its first and its second last step fails, and when it is done.
        for command, pointer, before, after in ((rs.candidate, "candidate.json", (True, False), (False, True)),
                                                (rs.publish, "stable.json", (False, True), (False, False))):
            for step, state in (("releases/7", before), ("git/", after)):
                with self.subTest(pointer=pointer, step=step), failing(step), self.assertRaises(urllib.error.HTTPError):
                    command(self.args)
                self.assertNotIn(pointer, self.gh.channels)
                self.assertEqual((self.gh.release["draft"], self.gh.release["prerelease"]), state)
            command(self.args)
            self.assertEqual(json.loads(self.gh.channels[pointer])["version"], V)
        # Once its channel names it, a release is finished; a candidate never takes a published one back,
        # and publish signs it again for nobody.
        with self.assertRaisesRegex(ValueError, "draft or a candidate"):
            rs.candidate(self.args)
        self.args.replace = True
        with self.assertRaisesRegex(ValueError, "draft or a candidate"):
            rs.publish(self.args)

    def test_a_version_is_signed_again_with_other_files_only_on_request(self):
        rs.candidate(self.args)
        rs.candidate(self.args)  # the same files: a re-run
        first = self.gh.channels["candidate.json"]
        # The version is built again from another commit: a new draft of the same tag.
        self.gh.release.update(draft=True, prerelease=False)
        manifest = json.loads(self.gh.asset("manifest.json"))
        name = f"cli-x86_64-unknown-linux-gnu-cpu-{V}.tar.zst"
        manifest["components"]["cli"]["x86_64-unknown-linux-gnu-cpu"] = self.gh.archive(name, b"another build", [])
        self.gh.add("manifest.json", json.dumps(manifest).encode())
        with self.assertRaisesRegex(ValueError, "already serves 1.2.3 with a different manifest.*--replace"):
            rs.candidate(self.args)
        self.assertEqual((self.gh.channels["candidate.json"], self.gh.release["draft"]), (first, True))
        self.args.replace = True
        rs.candidate(self.args)
        self.assertNotEqual(self.gh.channels["candidate.json"], first)

    def test_a_channel_moves_back_to_an_older_version_only_on_request(self):
        newer = json.dumps({"schema": 1, "version": "1.10.0", "manifest_sha256": "0" * 64})
        self.gh.channels.update({"candidate.json": newer, "stable.json": newer})
        assets = list(self.gh.release["assets"])
        for command, channel in ((rs.candidate, "candidate.json"), (rs.publish, "stable.json")):
            self.args.allow_older = False
            with self.subTest(channel=channel):
                with self.assertRaisesRegex(ValueError, "already serves 1.10.0; --allow-older"):
                    command(self.args)
                self.assertEqual((self.gh.channels[channel], self.gh.release["assets"]), (newer, assets))
                self.args.allow_older = True
                command(self.args)
                self.assertEqual(json.loads(self.gh.channels[channel])["version"], V)
                assets = list(self.gh.release["assets"])

    def test_a_half_uploaded_manifest_counts_as_missing(self):
        rs.candidate(self.args)
        self.gh.add("manifest.json", b"", state="starter")
        rs.publish(self.args)
        self.assertEqual(json.loads(self.gh.asset("manifest.json"))["channel"], "stable")


# CI installs minisign, so there its absence is an error, not a skip.
@unittest.skipUnless(shutil.which("minisign") or os.environ.get("CI"), "minisign is not installed")
class SignedSums(unittest.TestCase):
    def test_a_signature_that_the_primary_key_does_not_verify_stops_the_release(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            for name in ("primary", "other"):
                rs.subprocess.run(["minisign", "-G", "-W", "-p", temp / (name + ".pub"), "-s", temp / (name + ".key")], check=True, capture_output=True)
            primary = (temp / "primary.pub").read_text().splitlines()[-1]
            (temp / "manifest.json").write_text("{}")
            with self.assertRaises(rs.subprocess.CalledProcessError):
                rs.sign(temp / "manifest.json", temp / "other.key", "version=" + V, primary)

    def test_a_replaced_archive_and_its_sum_fail_the_signature_without_the_offline_key(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            key, pub = temp / "k.key", temp / "k.pub"
            rs.subprocess.run(["minisign", "-G", "-W", "-p", pub, "-s", key], check=True, capture_output=True)
            primary = pub.read_text().splitlines()[-1]
            archive = temp / f"cli-x86_64-unknown-linux-gnu-cpu-{V}.tar.zst"
            archive.write_bytes(b"real")
            sums = rs.sums({"components": {}, "runtimes": {}}, {}, [archive], temp)
            rs.sign(sums, key, "version=" + V, primary)
            verify = ["minisign", "-Vm", sums, "-P", primary]
            self.assertEqual(rs.subprocess.run(verify, capture_output=True).returncode, 0)
            # Someone with asset write access but no key swaps the archive and rewrites its sum.
            archive.write_bytes(b"evil")
            sums.write_text(hashlib.sha256(b"evil").hexdigest() + "  " + archive.name + "\n")
            self.assertNotEqual(rs.subprocess.run(verify, capture_output=True).returncode, 0)


class DraftHandoff(unittest.TestCase):
    def test_jobs_hand_files_over_through_a_fresh_draft_and_never_a_published_release(self):
        gh = FakeGitHub()
        with tempfile.TemporaryDirectory() as temp, mock.patch.dict(os.environ, {"RELEASES_WRITE": "t"}), \
                mock.patch.object(r, "api", gh.api), \
                mock.patch.object(r, "upload", lambda release, path, token: gh.add(path.name, path.read_bytes())), \
                mock.patch.object(r, "download", lambda asset, path, token: path.write_bytes(gh.blobs[asset["id"]])):
            temp = pathlib.Path(temp)

            def main(*argv):
                with mock.patch.object(sys, "argv", ["release-manifest.py", "--version", V, *argv]):
                    r.main()

            main("--open-draft")
            self.assertEqual(gh.release["assets"], [], "a re-tag must not inherit an earlier run's files")
            built = temp / ("cli-x86_64-unknown-linux-gnu-cpu-" + V + ".tar.zst")
            built.write_bytes(b"cli")
            main("--stage", str(built))
            gh.add("larch-installer-x86_64-unknown-linux-gnu", b"half", state="starter")
            main("--unstage", "--archives", str(temp / "dist"))
            self.assertEqual([p.name for p in (temp / "dist").iterdir()], [built.name], "a file still uploading is not handed over")
            self.assertEqual((temp / "dist" / built.name).read_bytes(), b"cli")

            gh.release["draft"] = False
            for argv in (["--open-draft"], ["--stage", str(built)], ["--unstage"]):
                with self.assertRaisesRegex(ValueError, "published release"):
                    main(*argv)
            self.assertEqual(len(gh.release["assets"]), 2)


class Unpacked(unittest.TestCase):
    def test_an_archive_whose_trailer_outgrows_the_pipe_buffer_still_reads(self):
        # tarfile stops at the end-of-archive block; what follows must be drained, or zstd sees a broken
        # pipe. A Windows pipe holds less than one tar record; this trailer outgrows a Linux pipe too.
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            (temp / "a").write_bytes(b"x")
            tar = temp / "a.tar"
            with r.tarfile.open(tar, "w", format=r.tarfile.PAX_FORMAT) as archive:
                archive.add(temp / "a", arcname="a")
            with tar.open("ab") as out:
                out.write(bytes(1 << 18))
            r.run("zstd", "-q", tar, "-o", temp / "a.tar.zst")
            self.assertEqual([name for name, *_ in r.inventory(temp / "a.tar.zst")], ["a"])


class BlasLibraries(unittest.TestCase):
    def test_hipblaslt_is_optional_per_target_and_rocblas_is_not(self):
        with tempfile.TemporaryDirectory() as temp:
            lib = pathlib.Path(temp)
            for name in ("rocblas/library/TensileLibrary_gfx1030.dat", "rocblas/library/TensileLibrary_gfx1100.dat",
                         "rocblas/library/index.yaml", "hipblaslt/library/TensileLibrary_gfx1100.dat", "hipblaslt/library/index.yaml"):
                (lib / name).parent.mkdir(parents=True, exist_ok=True)
                (lib / name).write_bytes(b"x")
            self.assertEqual(sorted(str(dest) for _, dest in r.blas_libraries(lib, "gfx1030")),
                             ["rocblas/library/TensileLibrary_gfx1030.dat", "rocblas/library/index.yaml"])
            self.assertEqual(len(r.blas_libraries(lib, "gfx1100")), 4)
            with self.assertRaisesRegex(ValueError, "rocBLAS library files for gfx1102"):
                r.blas_libraries(lib, "gfx1102")


class Notices(unittest.TestCase):
    def test_every_package_gets_the_licence_notices_and_the_font_licence(self):
        with tempfile.TemporaryDirectory() as temp:
            r.notices(pathlib.Path(temp))
            self.assertEqual(sorted(p.name for p in pathlib.Path(temp).iterdir()),
                             ["LICENSE", "NOTICE", "OFL.txt", "THIRD_PARTY_NOTICES"])
            self.assertIn("SIL Open Font License", (pathlib.Path(temp) / "OFL.txt").read_text())

    def test_the_audit_names_a_package_or_bundle_without_them(self):
        with tempfile.TemporaryDirectory() as temp:
            group = pathlib.Path(temp)
            for folder in ("cli", "app/Contents/Resources", "setup", "setup/Larch Setup.app/Contents/Resources"):
                (group / folder).mkdir(parents=True)
                r.notices(group / folder)
            self.assertEqual(r.missing_notices(group), [])
            (group / "app/Contents/Resources/OFL.txt").unlink()
            (group / "setup/Larch Setup.app/Contents/Resources/NOTICE").unlink()
            self.assertEqual(r.missing_notices(group), ["app/Contents/Resources/OFL.txt",
                                                        "setup/Larch Setup.app/Contents/Resources/NOTICE"])


class Retried(unittest.TestCase):
    def test_server_errors_retry_and_client_errors_do_not(self):
        calls = []
        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.HTTPError("u", 500, "Internal Server Error", {}, None)
            return "ok"
        with mock.patch.object(r.time, "sleep"):
            self.assertEqual(r.retried(flaky), "ok")
            self.assertEqual(len(calls), 3)
            missing = mock.Mock(side_effect=urllib.error.HTTPError("u", 404, "Not Found", {}, None))
            with self.assertRaises(urllib.error.HTTPError):
                r.retried(missing)
            self.assertEqual(missing.call_count, 1)


if __name__ == "__main__":
    unittest.main()
