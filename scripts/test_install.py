"""install.sh against a curl that fails as a bad connection does. No test here reaches the network."""
import os
import pathlib
import stat
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("install.sh")
# Exits with the next code in $CODES (0 once they are used up) and writes a pointer no install goes on from.
CURL = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in *--config*) cat >> "$CALLS.stdin" ;; esac
n=$(wc -l < "$CALLS")
code=$(echo "$CODES" | cut -d' ' -f"$n")
while [ $# -gt 0 ]; do [ "$1" = --output ] && out=$2; shift; done
[ "${code:-0}" = 0 ] || { echo "curl: ($code) test" >&2; exit "$code"; }
echo '{"schema": 0}' > "$out"
"""


@unittest.skipUnless(os.uname().sysname == "Linux" and os.uname().machine == "x86_64", "install.sh picks its reader by system")
class Install(unittest.TestCase):
    def install(self, codes, **env):
        """Runs install.sh; returns its error text, how often it called curl, and what curl read."""
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for name, text in (("curl", CURL), ("sleep", "#!/bin/sh\n")):
                (d / name).write_text(text)
                (d / name).chmod(stat.S_IRWXU)
            calls = d / "calls"
            env = {"PATH": f"{d}:{os.environ['PATH']}", "HOME": str(d), "TMPDIR": str(d), "CALLS": str(calls),
                   "CODES": codes, **env}
            r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=60)
            self.assertNotEqual(r.returncode, 0)
            read = calls.with_name("calls.stdin")
            return r, len(calls.read_text().splitlines()), read.read_text() if read.exists() else ""

    def test_a_dropped_connection_is_tried_again(self):
        for code in (7, 18, 35, 52, 56):
            r, calls, _ = self.install(f"{code} {code}")
            self.assertEqual(calls, 3, code)
            self.assertIn("invalid channel pointer", r.stderr)

    def test_it_stops_after_three_tries_and_at_once_on_an_answer(self):
        r, calls, _ = self.install("56 56 56 56")
        self.assertEqual((calls, r.returncode), (3, 56))
        r, calls, _ = self.install("22")  # GitHub answered: 404
        self.assertEqual((calls, r.returncode), (1, 22))

    def test_each_try_sends_the_token_and_only_on_stdin(self):
        r, calls, read = self.install("56 0", LARCH_RELEASES_TOKEN="secret")
        self.assertEqual(calls, 2)
        self.assertEqual(read.count("Bearer secret"), 2)
        self.assertNotIn("secret", r.stderr)


if __name__ == "__main__":
    unittest.main()
