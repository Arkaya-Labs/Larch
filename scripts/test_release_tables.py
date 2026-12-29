"""Tests for the PDF table readers' package in scripts/release-manifest.py:
python3 -m unittest scripts/test_release_tables.py -v"""

import argparse
import importlib.util
import json
import pathlib
import re
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

HERE = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("release_manifest", HERE / "release-manifest.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
PINS = tomllib.loads((r.TABLES / "readers.toml").read_text())
CPYTHON = {"python_version": "3.12.13", "licenses": ["Python-2.0", "CNRI-Python"],
           "build_info": {"extensions": {"_ssl": [{"licenses": ["OpenSSL"]}], "_ctypes": [{"licenses": None}]}}}


def site(folder, *packages):
    """A site-packages folder whose dist-info METADATA files say what `packages` gives."""
    for name, version, headers in packages:
        meta = folder / f"{name}-{version}.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n" + "".join(f"{k}: {v}\n" for k, v in headers))
    return folder


class LicenseGate(unittest.TestCase):
    licenses = {"allow": ["MIT", "Apache-2.0", "BSD-3-Clause", "Python-2.0", "CNRI-Python", "OpenSSL"],
                "models": {"org/model": "Apache-2.0"}, "reviewed": {"vague==1.0": "BSD-3-Clause"}}

    def gate(self, *packages, models=(("org/model", "a" * 40),)):
        with tempfile.TemporaryDirectory() as temp:
            return r.license_gate(site(pathlib.Path(temp), *packages), CPYTHON, list(models), self.licenses)

    def test_an_expression_a_classifier_a_plain_identifier_or_a_review_each_name_the_license(self):
        rows = dict(self.gate(("expr", "1", [("License-Expression", "MIT OR Apache-2.0")]),
                              ("classified", "2", [("Classifier", "License :: OSI Approved :: MIT License")]),
                              ("plain", "3", [("License", "BSD-3-Clause")]),
                              ("vague", "1.0", [("License", "BSD"), ("Classifier", "License :: OSI Approved :: MIT License")])))
        self.assertEqual(rows["expr 1"], "MIT OR Apache-2.0")
        self.assertEqual(rows["classified 2"], "MIT")
        self.assertEqual(rows["plain 3"], "BSD-3-Clause")
        # The review wins over what the metadata says.
        self.assertEqual(rows["vague 1.0"], "BSD-3-Clause")
        self.assertEqual(rows["CPython 3.12.13 (python-build-standalone)"], "Python-2.0 AND CNRI-Python AND OpenSSL")
        self.assertEqual(rows["org/model at " + "a" * 40], "Apache-2.0")

    def test_a_license_outside_the_allow_list_or_none_at_all_fails_naming_each(self):
        with self.assertRaises(ValueError) as caught:
            self.gate(("copyleft", "1", [("License-Expression", "GPL-3.0-only")]),
                      ("silent", "2", [("License", "see the LICENSE file")]),
                      ("vague", "2.0", [("License", "BSD")]),
                      models=(("org/model", "a" * 40), ("other/model", "b" * 40)))
        text = str(caught.exception)
        for name in ("copyleft 1: GPL-3.0-only", "silent 2: no license stated", "vague 2.0: BSD", "other/model at"):
            self.assertIn(name, text)

    def test_the_committed_pins_name_an_allowed_license_for_every_model_and_review(self):
        allow = set(PINS["licenses"]["allow"])
        for reader in PINS["readers"].values():
            for model in reader["models"]:
                self.assertEqual(r.unlicensed(PINS["licenses"]["models"][model["repo"]], allow), [])
        for expression in PINS["licenses"]["reviewed"].values():
            self.assertEqual(r.unlicensed(expression, allow), [])


class Pins(unittest.TestCase):
    def test_every_model_file_is_pinned_by_revision_size_and_hash_to_a_path_inside_its_reader(self):
        for name, reader in PINS["readers"].items():
            self.assertTrue(reader["models"], name)
            for model in reader["models"]:
                self.assertRegex(model["revision"], r"^[0-9a-f]{40}$")
                self.assertRegex(model["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(model["size"], 0)
                self.assertEqual(r.relative(model["dest"]), model["dest"])
                self.assertNotIn(".cache", model["dest"])

    def test_every_target_has_a_python_and_a_lock_per_reader_that_pins_every_package_by_hash(self):
        for target, python in PINS["python"]["targets"].items():
            self.assertIn(target, r.TARGETS)
            self.assertRegex(python["sha256"] + python["full_sha256"], r"^[0-9a-f]{128}$")
            for name in PINS["readers"]:
                lock = (r.TABLES / f"{name}-{target}.txt").read_text()
                requirements = [l for l in lock.splitlines() if l and not l[0].isspace() and not l.startswith("#")]
                self.assertTrue(requirements)
                for line in requirements:
                    self.assertRegex(line, r"^[A-Za-z0-9._-]+==[^ ]+ \\$")
                self.assertEqual(len(re.findall(r"(?m)^[A-Za-z0-9._-]+==", lock)), len(requirements))
                self.assertGreaterEqual(lock.count("--hash=sha256:"), len(requirements))

    def test_the_package_name_is_canonical(self):
        self.assertTrue(r.ARCHIVE.fullmatch("tables-aarch64-apple-darwin-cpu-1.2.3.tar.zst"))

    def test_a_target_without_pins_or_off_its_own_platform_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            args = argparse.Namespace(target="x86_64-pc-windows-msvc", archives=pathlib.Path(temp), version="1.2.3")
            with self.assertRaisesRegex(ValueError, "no table reader pins"):
                r.tables(args)
            args.target = "aarch64-apple-darwin"
            with mock.patch.object(sys, "platform", "linux"), self.assertRaisesRegex(ValueError, "own platform"):
                r.tables(args)


class Payload(unittest.TestCase):
    def test_the_nested_archive_must_match_the_inventory_beside_it(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = pathlib.Path(temp)
            (temp / "payload/docling/venv/bin").mkdir(parents=True)
            (temp / "payload/docling/venv/bin/docling").write_text("#!/bin/sh\n")
            (temp / "payload/indra/models").mkdir(parents=True)
            (temp / "payload/indra/models/det.onnx").write_bytes(b"onnx")
            stage = temp / "tables"
            files = r.pack(temp / "payload", stage / "payload.tar.zst")
            self.assertEqual([f[0] for f in files], ["docling/venv/bin/docling", "indra/models/det.onnx"])
            (stage / "payload.json").write_text(json.dumps([list(f) for f in files]))
            unpacked = r.table_payload(stage)
            self.assertEqual((unpacked / "indra/models/det.onnx").read_bytes(), b"onnx")
            files[1] = (files[1][0], "0" * 64, files[1][2])
            (stage / "payload.json").write_text(json.dumps([list(f) for f in files]))
            with self.assertRaisesRegex(ValueError, "differs from its inventory"):
                r.table_payload(stage)

    def test_mach_o_and_elf_files_are_native_and_scripts_are_not(self):
        with tempfile.TemporaryDirectory() as temp:
            for name, head, native in (("macho", b"\xcf\xfa\xed\xfe", True), ("fat", b"\xca\xfe\xba\xbe", True),
                                       ("elf", b"\x7fELF", True), ("script", b"#!/bin/sh\n", False), ("empty", b"", False)):
                path = pathlib.Path(temp) / name
                path.write_bytes(head + b"rest")
                self.assertEqual(r.native_binary(path), native, name)


if __name__ == "__main__":
    unittest.main()
