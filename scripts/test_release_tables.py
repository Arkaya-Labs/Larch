"""Tests for the PDF table readers' package in scripts/release-manifest.py:
python3 -m unittest scripts/test_release_tables.py -v"""

import argparse
import importlib.util
import json
import pathlib
import re
import shutil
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
    """A site-packages folder whose dist-info METADATA files say what `packages` gives; a package's fourth
    item, when there is one, is the paths its RECORD lists."""
    for name, version, headers, *record in packages:
        meta = folder / f"{name}-{version}.dist-info/METADATA"
        meta.parent.mkdir(parents=True)
        meta.write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n" + "".join(f"{k}: {v}\n" for k, v in headers))
        if record:
            meta.with_name("RECORD").write_text("".join(f"{p},sha256=x,1\n" for p in record[0]))
    return folder


class LicenseGate(unittest.TestCase):
    licenses = {"allow": ["MIT", "Apache-2.0", "BSD-3-Clause", "Python-2.0", "CNRI-Python", "OpenSSL"],
                "models": {"org/model": "Apache-2.0"}, "reviewed": {"vague==1.0": "BSD-3-Clause"}}

    def gate(self, *packages, models=(("org/model", "a" * 40),), sources=()):
        with tempfile.TemporaryDirectory() as temp:
            return r.license_gate(site(pathlib.Path(temp), *packages), CPYTHON, list(models), self.licenses, sources)

    def test_a_wheel_that_bundles_libraries_or_vendors_packages_needs_a_review(self):
        # shapely's GEOS and setuptools' autocommand passed as BSD and MIT by their metadata (#119 review).
        bundles = [("geo", "2.2", [("License-Expression", "BSD-3-Clause")], ["geo/__init__.py", "geo/.dylibs/libgeos.3.14.1.dylib"]),
                   ("tools", "84", [("License-Expression", "MIT")], ["tools/_vendor/autocommand/__init__.py", "tools/core.py"]),
                   ("rt", "1", [("License-Expression", "MIT")], ["rt/lib/libspatialindex.dylib"]),
                   ("linux", "1", [("License-Expression", "MIT")], ["linux.libs/libgfortran-1a2b.so.5.0.0"])]
        with self.assertRaises(ValueError) as caught:
            self.gate(*bundles)
        text = str(caught.exception)
        for name in ("geo 2.2: bundles geo/.dylibs,", "tools 84: bundles tools/_vendor/autocommand,", "rt 1: bundles rt/lib/libspatialindex.dylib,",
                     "linux 1: bundles linux.libs,"):
            self.assertIn(name, text)
        # A pure-Python wheel and an extension module are what their metadata says.
        rows = dict(self.gate(("plain", "1", [("License-Expression", "MIT")], ["plain/__init__.py", "plain/_speed.cpython-312-darwin.so"])))
        self.assertEqual(rows["plain 1"], "MIT")

    def test_a_license_classifier_the_gate_does_not_know_needs_a_review_whatever_else_the_metadata_says(self):
        for headers in ([("Classifier", "License :: OSI Approved :: GNU General Public License v3 (GPLv3)"), ("License", "MIT")],
                        [("Classifier", "License :: Other/Proprietary License"), ("Classifier", "License :: OSI Approved :: MIT License")],
                        [("Classifier", "License :: Public Domain"), ("License-Expression", "MIT")]):
            with self.subTest(headers=headers), self.assertRaisesRegex(ValueError, "odd 1: the license classifier 'License :: "):
                self.gate(("odd", "1", headers))
        licenses = dict(self.licenses, reviewed={"odd==1": "MIT"})
        with tempfile.TemporaryDirectory() as temp:
            folder = site(pathlib.Path(temp), ("odd", "1", [("Classifier", "License :: Other/Proprietary License")]))
            self.assertEqual(dict(r.license_gate(folder, CPYTHON, [], licenses))["odd 1"], "MIT")

    def test_a_copyleft_license_passes_only_with_its_source_pinned(self):
        self.licenses = dict(self.licenses, with_source=["LGPL-2.1-only"], reviewed={"geo==2.2": "BSD-3-Clause AND LGPL-2.1-only"})
        geo = ("geo", "2.2", [], ["geo/.dylibs/libgeos.dylib"])
        with self.assertRaisesRegex(ValueError, r"geo 2.2: LGPL-2.1-only \(pin its source in \[\[sources\]\]\)"):
            self.gate(geo)
        with self.assertRaisesRegex(ValueError, "other 1: LGPL-2.1-only"):
            self.gate(("other", "1", [("License-Expression", "LGPL-2.1-only")]), sources=[{"packages": ["geo==2.2"]}])
        rows = dict(self.gate(geo, sources=[{"packages": ["geo==2.2"]}]))
        self.assertEqual(rows["geo 2.2"], "BSD-3-Clause AND LGPL-2.1-only")
        # A copyleft license outside `with_source` fails, source or not.
        with self.assertRaisesRegex(ValueError, "gpl 1: GPL-3.0-only$"):
            self.gate(("gpl", "1", [("License-Expression", "GPL-3.0-only")]), sources=[{"packages": ["gpl==1"]}])

    def test_an_expression_a_classifier_a_plain_identifier_or_a_review_each_name_the_license(self):
        rows = dict(self.gate(("expr", "1", [("License-Expression", "MIT OR Apache-2.0")]),
                              ("classified", "2", [("Classifier", "License :: OSI Approved :: MIT License")]),
                              # The bare parent classifier names no license, so it neither counts nor needs a review.
                              ("parent", "4", [("Classifier", "License :: OSI Approved"), ("Classifier", "License :: OSI Approved :: MIT License")]),
                              ("plain", "3", [("License", "BSD-3-Clause")]),
                              ("vague", "1.0", [("License", "BSD"), ("Classifier", "License :: OSI Approved :: MIT License")])))
        self.assertEqual(rows["expr 1"], "MIT OR Apache-2.0")
        self.assertEqual(rows["classified 2"], "MIT")
        self.assertEqual(rows["parent 4"], "MIT")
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
        allow, copyleft = set(PINS["licenses"]["allow"]), set(PINS["licenses"]["with_source"])
        sourced = {p for source in PINS["sources"] for p in source["packages"]}
        for reader in PINS["readers"].values():
            for model in reader["models"]:
                self.assertEqual(r.unlicensed(PINS["licenses"]["models"][model["repo"]], allow), [])
        for key, expression in PINS["licenses"]["reviewed"].items():
            outside = set(r.unlicensed(expression, allow))
            with self.subTest(key=key):
                self.assertLessEqual(outside, copyleft)
                # A copyleft license needs its source pinned; a source, a package under one.
                self.assertEqual(bool(outside), key in sourced)


class Pins(unittest.TestCase):
    def test_every_source_is_pinned_by_hash_and_size_for_a_package_a_lock_pins(self):
        locked = {line.split(" ")[0] for path in r.TABLES.glob("*-*.txt") for line in path.read_text().splitlines() if "==" in line and not line[0].isspace()}
        files = [source["file"] for source in PINS["sources"]]
        self.assertEqual(len(files), len(set(files)))
        for source in PINS["sources"]:
            with self.subTest(source=source["file"]):
                self.assertRegex(source["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(source["size"], 0)
                self.assertRegex(source["url"], r"^https://")
                self.assertEqual(pathlib.PurePath(source["file"]).name, source["file"])
                self.assertLessEqual(set(source["packages"]), locked)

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
            # The size the manifest signs: every payload file's bytes, read from the packed archive.
            shutil.rmtree(unpacked)
            r.pack(stage, temp / "tables.tar.zst")
            self.assertEqual(r.payload_size(temp / "tables.tar.zst"), len("#!/bin/sh\n") + len(b"onnx"))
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
