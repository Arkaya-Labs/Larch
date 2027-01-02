#!/usr/bin/env python3
"""Build, audit and inventory release packages using the standard library and native tools."""
import argparse
import contextlib
import email
import hashlib
import http.client
import json
import os
from pathlib import Path, PurePosixPath
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
REPO = "Arkaya-Labs/Larch"
CUDA = "https://developer.download.nvidia.com/compute/cuda/redist"
CUDA_VERSION = "13.4.2"
ROCM = "rocm/dev-ubuntu-24.04:10.0.0-full@sha256:a90cf047f615abe70fbef83c64def0a2d549ef37a39c8ea545430aba4981b374"
TARGETS = ("x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc", "aarch64-apple-darwin")
VERSION = r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
ARCHIVE = re.compile(r"^(cli|app|setup|tables|cuda|rocm-gfx[0-9]+)-(" + "|".join(TARGETS) + r")-(cpu|cuda|hip|metal)-(" + VERSION + r")\.tar\.zst$")
# Linux libraries the user's system provides, so no runtime package ships them: glibc, the GPU driver's, and
# the X11 keyboard stack the app and the installer window link (the packages .github/actions/release-tools
# installs; Wayland, Vulkan and fontconfig are loaded at run time, not linked).
# The PDF table readers' pins: Python, hash-locked packages, model files and the license gate (readers.toml).
TABLES = ROOT / "crates/larch-setup/release/tables"
# The targets whose release ships the table readers, as release.yml's version job decides.
TABLE_TARGETS = ("aarch64-apple-darwin",)
# The SPDX identifiers of the license classifiers the readers' packages state instead of an expression.
CLASSIFIERS = {"MIT License":"MIT", "BSD License":"BSD-3-Clause", "Apache Software License":"Apache-2.0", "Mozilla Public License 2.0 (MPL 2.0)":"MPL-2.0", "Python Software Foundation License":"PSF-2.0", "ISC License (ISCL)":"ISC"}
SYSTEM_LIBS = re.compile(r"(?:lib(?:c|m|pthread|dl|rt|gcc_s|stdc\+\+|cuda|drm|drm_amdgpu|numa|tinfo|z|elf|atomic|xcb|xcb-xkb|xkbcommon|xkbcommon-x11|Xau|Xdmcp|bsd|md)\.so(?:\.[0-9]+)*|ld-linux-x86-64\.so\.2)")


def valid_version(value):
    """Match the installer version grammar before editing any files."""
    if not re.fullmatch(VERSION, value):
        return False
    core, _, pre = value.partition("-")
    return all(int(v) <= 2**64 - 1 for v in core.split(".")) and not any(p.isdigit() and len(p) > 1 and p.startswith("0") for p in pre.split("."))


def version_order(value):
    """Sort key of a valid_version() string in semver order: a prerelease comes before its release."""
    core, _, pre = value.partition("-")
    return [int(v) for v in core.split(".")], not pre, [(not p.isdigit(), int(p) if p.isdigit() else p) for p in pre.split(".")]


def run(*args, **kwargs):
    """Treat a native tool failure as a release failure."""
    return subprocess.run([str(a) for a in args], check=True, **kwargs)


def output(*args, env=None):
    """Capture inspector results without exposing environments."""
    return run(*args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout


def sha(path):
    """Hash large archives without loading them into memory."""
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(value):
    """Apply installer path restrictions before touching the filesystem."""
    value.encode("utf-8", "strict")
    if not value or value.startswith("/") or "\\" in value or ":" in value:
        raise ValueError("unsafe package path")
    parts = [p for p in value.split("/") if p not in ("", ".")]
    for part in parts:
        stem = part.split(".")[0].upper()
        if part == ".." or part.endswith((".", " ")) or any(unicodedata.category(c) == "Cc" or c in '<>"|?*' for c in part) or stem in {"CON", "PRN", "AUX", "NUL"} or re.fullmatch(r"(?:COM|LPT)[1-9¹²³]", stem):
            raise ValueError("unsafe package path")
    if not parts:
        raise ValueError("empty package path")
    return "/".join(parts)


def link_target(path, target):
    """Prove that a package symlink stays inside its component."""
    if not target or target.startswith("/") or "\\" in target or ":" in target or any(unicodedata.category(c) == "Cc" for c in target):
        raise ValueError("unsafe symlink")
    parts = [p for p in target.split("/") if p not in ("", ".")]
    named = False
    resolved = path.split("/")[:-1]
    for part in parts:
        if part == "..":
            if named or not resolved:
                raise ValueError("ambiguous or escaping symlink")
            resolved.pop()
        else:
            relative(part)
            named = True
            resolved.append(part)
    normalized = "/".join(parts) or "."
    return normalized, "/".join(resolved)


@contextlib.contextmanager
def unpacked(path):
    """Stream the codec output while retaining the original validation failure."""
    process = subprocess.Popen(["zstd", "-q", "-d", "--memory=128MB", "-c", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        yield process.stdout
    finally:
        failed = sys.exc_info()[0] is not None
        if not failed:
            # tarfile stops at the end-of-archive block, which can leave the last record unread; a
            # Windows pipe buffer cannot hold it, so zstd would fail with a broken pipe.
            while process.stdout.read(1 << 16):
                pass
        elif process.poll() is None:
            process.kill()
        process.stdout.close()
        error = process.stderr.read()
        process.stderr.close()
        status = process.wait()
        if status and not failed:
            raise ValueError("zstd decode failed: " + error.decode(errors="replace")[:512])


def inventory(path):
    """Describe every archive file and refuse aliases, escapes and special devices."""
    files, hard, symbolic, explicit_dirs = {}, {}, {}, set()
    with unpacked(path) as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for entry in archive:
            if entry.isdir() and entry.name in (".", "./"):
                continue
            name = relative(entry.name.rstrip("/") if entry.isdir() else entry.name)
            if entry.isdir():
                if name in explicit_dirs:
                    raise ValueError("duplicate directory")
                explicit_dirs.add(name)
                continue
            if name in files or name in hard or name in symbolic:
                raise ValueError("duplicate file")
            if entry.type in (tarfile.REGTYPE, tarfile.AREGTYPE):
                if not 0 <= entry.size <= 2**64 - 1:
                    raise ValueError("invalid file size")
                with archive.extractfile(entry) as content:
                    digest = hashlib.file_digest(content, "sha256").hexdigest()
                files[name] = (digest, entry.size)
            elif entry.issym():
                target, resolved = link_target(name, entry.linkname)
                symbolic[name] = resolved
                files[name] = (hashlib.sha256(b"symlink\0" + target.encode()).hexdigest(), len(target.encode()))
            elif entry.islnk():
                hard[name] = relative(entry.linkname)
            else:
                raise ValueError("unsupported archive entry type")
    while hard:
        progress = False
        for name, target in list(hard.items()):
            if target in files and target not in symbolic:
                files[name] = files[target]
                del hard[name]
                progress = True
        if not progress:
            raise ValueError("hardlink target is missing or cyclic")
    aliases = set()
    dirs = set()
    spellings = {}
    for name in files:
        if name.casefold() in aliases:
            raise ValueError("case-aliasing inventory")
        aliases.add(name.casefold())
        parents = [str(p) for p in PurePosixPath(name).parents if str(p) != "."]
        for path in [name, *parents]:
            previous = spellings.setdefault(path.casefold(), path)
            if previous != path:
                raise ValueError("case-aliasing package directory")
        dirs.update(parents)
    if any(p.casefold() in aliases for p in dirs) or not explicit_dirs.issubset(dirs):
        raise ValueError("file/directory collision or unlisted empty directory")
    for name, target in symbolic.items():
        for _ in range(len(symbolic) + 1):
            parts = target.split("/") if target else []
            for i in range(1, len(parts) + 1):
                prefix = "/".join(parts[:i])
                if prefix in symbolic:
                    target = "/".join(filter(None, [symbolic[prefix], *parts[i:]]))
                    break
            else:
                if target not in files and target not in dirs and target != "":
                    raise ValueError("dangling symlink")
                break
        else:
            raise ValueError("cyclic symlink")
    return [(name, *files[name]) for name in sorted(files)]


# The licence and notices that travel with every packaged binary. The app and the installer window
# have the OFL fonts compiled in, and the font licence must accompany each copy (THIRD_PARTY_NOTICES).
NOTICES = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES", "apps/desktop/assets/fonts/OFL.txt")


def notices(folder):
    """Copy the licence and notice files into a package or bundle folder."""
    for name in NOTICES:
        shutil.copy2(ROOT / name, folder / Path(name).name)


def missing_notices(group):
    """Name each licence file missing from the cli, app, setup and tables packages unpacked in `group`,
    including the Resources folder of every macOS bundle in them."""
    missing = []
    for component in ("cli", "app", "setup", "tables"):
        folder = group / component
        if not folder.is_dir():
            continue
        places = [folder / "Contents/Resources" if (folder / "Contents").is_dir() else folder]
        places += [bundle / "Contents/Resources" for bundle in sorted(folder.glob("*.app"))]
        for place in places:
            missing += [str((place / Path(name).name).relative_to(group)) for name in NOTICES if not (place / Path(name).name).is_file()]
    return missing


def pack(source, dest, options=("-19",)):
    """Write a canonical component archive and return its verified inventory."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tar = Path(temp) / "payload.tar"
        with tarfile.open(tar, "w", format=tarfile.PAX_FORMAT) as archive:
            for path in sorted(source.rglob("*")):
                if not path.is_dir() or path.is_symlink():
                    archive.add(path, arcname=path.relative_to(source).as_posix(), recursive=False)
        run("zstd", "-q", "-f", *options, "--long=27", tar, "-o", dest)
    return inventory(dest)


def prepare(version):
    """Set release versions and update both lockfiles offline."""
    if not valid_version(version):
        raise ValueError("tag must contain a supported semantic version")
    path = ROOT / "Cargo.toml"
    text = path.read_text()
    text, count = re.subn(r'(\[workspace\.package\][\s\S]*?\nversion\s*=\s*)"[^"]+"', lambda m: m[1] + json.dumps(version), text, count=1)
    if count != 1:
        raise ValueError("workspace version is missing")
    path.write_text(text)
    desktop = ROOT / "apps/desktop"
    path = desktop / "Cargo.toml"
    text, count = re.subn(r'(?m)^(version\s*=\s*)"[^"]+"', lambda m: m[1] + json.dumps(version), path.read_text(), count=1)
    if count != 1:
        raise ValueError("desktop package version is missing")
    path.write_text(text)
    run("cargo", "update", "--workspace", "--offline", cwd=ROOT)
    run("cargo", "update", "--workspace", "--offline", "--manifest-path", desktop / "Cargo.toml", cwd=ROOT)


def build(args):
    """Build locked components with the required deployment and CRT settings."""
    prepare(args.version)
    target, flavour, dest = args.build, args.flavour, args.archives
    windows = "windows" in target
    env = dict(os.environ, LARCH_BACKEND=flavour.upper())
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    # Git Bash puts its own link.exe first on PATH, and inside a developer shell rustc takes PATH's.
    # os.environ, not env: only os.environ matches Windows variable names case-insensitively.
    if windows and os.environ.get("VCToolsInstallDir"):
        env["CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER"] = str(Path(os.environ["VCToolsInstallDir"]) / "bin/Hostx64/x64/link.exe")
    suffix = ".exe" if windows else ""
    desktop = ROOT / "apps/desktop"
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        if args.setup_only:
            base = dict(env)
            actual = "x86_64-unknown-linux-musl" if "linux" in target else target
            if "linux" in target:
                env["CC_x86_64_unknown_linux_musl"] = "musl-gcc"
                env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_LINKER"] = "musl-gcc"
            env["LARCH_BACKEND"] = "CPU"
            env["CARGO_TARGET_DIR"] = str((ROOT.parent / ("target-setup-" + target)).resolve())
            if target == "aarch64-apple-darwin":
                env["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
            if windows:
                env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static"
            run("cargo", "build", "--locked", "--release", "-p", "larch-setup", "--target", actual, cwd=ROOT, env=env)
            source = Path(env["CARGO_TARGET_DIR"]) / actual / "release" / ("larch-setup" + suffix)
            stage = temp / "setup"
            stage.mkdir()
            shutil.copy2(source, stage / source.name)
            notices(stage)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest / ("larch-setup-" + target + suffix))
            window(args, base, temp, stage)
            pack(stage, dest / f"setup-{target}-cpu-{args.version}.tar.zst")
            return
        if windows:
            env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static"
        if "apple" in target:
            env["MACOSX_DEPLOYMENT_TARGET"] = "26.0"
        env["CARGO_TARGET_DIR"] = str(Path(os.environ.get("CARGO_TARGET_DIR", ROOT.parent / ("target-release-" + flavour + "-" + target))).resolve())
        if "linux" in target:
            origin = "$ORIGIN"
            if flavour == "cuda":
                origin += ":$ORIGIN/../cuda"
            elif flavour == "hip":
                origin += "".join(":$ORIGIN/../rocm-" + g for g in json.loads((ROOT / "crates/larch-setup/release/rules.json").read_text())["hip_targets"])
            env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C link-arg=-Wl,--disable-new-dtags -C link-arg=-Wl,-rpath," + origin
        run("cargo", "build", "--locked", "--release", "-p", "larch", "-p", "larch-agent", "--target", target, cwd=ROOT, env=env)
        run("cargo", "build", "--locked", "--release", "--manifest-path", desktop / "Cargo.toml", "--target", target, cwd=ROOT, env=env)
        bins = Path(env["CARGO_TARGET_DIR"]) / target / "release"
        cli = temp / "cli"
        cli.mkdir()
        for name in ("larch", "larch-agent"):
            shutil.copy2(bins / (name + suffix), cli / (name + suffix))
        notices(cli)
        app = temp / "app"
        app.mkdir()
        if "apple" in target:
            executable = app / "Contents/MacOS"
            executable.mkdir(parents=True)
            shutil.copy2(bins / "larch-desktop", executable / "larch-desktop")
            resources = app / "Contents/Resources"
            resources.mkdir()
            shutil.copy2(desktop / "icons/icon.icns", resources / "icon.icns")
            notices(resources)
            (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable":"larch-desktop", "CFBundleIdentifier":"com.arkaya-labs.larch", "CFBundleName":"Larch", "CFBundlePackageType":"APPL", "CFBundleShortVersionString":args.version, "CFBundleVersion":args.version, "CFBundleIconFile":"icon.icns", "LSMinimumSystemVersion":"26.0"}))
            run("codesign", "--force", "--sign", "-", app)
        else:
            shutil.copy2(bins / ("larch-desktop" + suffix), app / ("larch-desktop" + suffix))
            notices(app)
        for name, directory in (("cli", cli), ("app", app)):
            pack(directory, dest / f"{name}-{target}-{flavour}-{args.version}.tar.zst")


def window(args, env, temp, stage):
    """Build the installer window, which runs itself as larch-setup: the download people double-click,
    and a copy in setup's package for the uninstall entry and launchers."""
    target, windows = args.build, "windows" in args.build
    path = ROOT / "apps/setup/Cargo.toml"
    text, count = re.subn(r'(?m)^(version\s*=\s*)"[^"]+"', lambda m: m[1] + json.dumps(args.version), path.read_text(), count=1)
    if count != 1:
        raise ValueError("installer window version is missing")
    path.write_text(text)
    # Its path dependencies (larch-setup and what it links) took the release version from prepare().
    run("cargo", "update", "--workspace", "--offline", "--manifest-path", path, cwd=ROOT)
    env["CARGO_TARGET_DIR"] = str((ROOT.parent / ("target-window-" + target)).resolve())
    if windows:
        env["RUSTFLAGS"] = env.get("RUSTFLAGS", "") + " -C target-feature=+crt-static"
    if "apple" in target:
        env["MACOSX_DEPLOYMENT_TARGET"] = "11.0"
    run("cargo", "build", "--locked", "--release", "--manifest-path", path, "--target", target, cwd=ROOT, env=env)
    binary = Path(env["CARGO_TARGET_DIR"]) / target / "release" / ("larch-installer" + (".exe" if windows else ""))
    dest = args.archives
    dest.mkdir(parents=True, exist_ok=True)
    if "apple" in target:
        app = temp / "Larch Setup.app"
        (app / "Contents/MacOS").mkdir(parents=True)
        (app / "Contents/Resources").mkdir()
        shutil.copy2(binary, app / "Contents/MacOS/larch-installer")
        shutil.copy2(ROOT / "apps/desktop/icons/icon.icns", app / "Contents/Resources/icon.icns")
        notices(app / "Contents/Resources")
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleExecutable":"larch-installer", "CFBundleIdentifier":"com.arkaya-labs.larch.setup", "CFBundleName":"Larch Setup", "CFBundlePackageType":"APPL", "CFBundleShortVersionString":args.version, "CFBundleVersion":args.version, "CFBundleIconFile":"icon.icns", "LSMinimumSystemVersion":"11.0", "NSHighResolutionCapable":True}))
        run("codesign", "--force", "--sign", "-", app)
        shutil.copytree(app, stage / app.name, symlinks=True)
        # The Mac download: a disk image holding only this bundle, which release-sign checks file for
        # file against setup's package before it lists the image in SHA256SUMS.
        disk = temp / "disk"
        disk.mkdir()
        shutil.copytree(app, disk / app.name, symlinks=True)
        image = dest / f"larch-installer-{target}.dmg"
        # hdiutil on hosted runners can fail for a moment with "Resource busy"; a retry clears it.
        for attempt in range(3):
            try:
                run("hdiutil", "create", "-volname", "Larch", "-srcfolder", disk, "-fs", "APFS", "-format", "UDZO", "-ov", image)
                break
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                time.sleep(10)
    else:
        suffix = ".exe" if windows else ""
        shutil.copy2(binary, dest / f"larch-installer-{target}{suffix}")
        shutil.copy2(binary, stage / f"larch-installer{suffix}")


class NoRedirectAuth(urllib.request.HTTPRedirectHandler):
    """Apply the same no-redirect-auth rule as the installer transport."""
    def redirect_request(self, request, *args, **kwargs):
        """Strip authorization even when a redirect stays on the same host."""
        redirected = super().redirect_request(request, *args, **kwargs)
        if redirected:
            redirected.remove_header("Authorization")
        return redirected


def request(url, *, token=None, data=None, method=None, content_type="application/json", size=None, accept="application/vnd.github+json"):
    """Keep bearer credentials off every redirect."""
    headers = {"User-Agent":"larch-release", "Accept":accept}
    if token:
        headers["Authorization"] = "Bearer " + token
    if data is not None:
        headers["Content-Type"] = content_type
    if size is not None:
        headers["Content-Length"] = str(size)
    return urllib.request.build_opener(NoRedirectAuth()).open(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=120)


def retried(call):
    """Retry a read through GitHub's transient 5xx answers and dropped connections, which otherwise fail a whole release stage."""
    for wait in (5, 20, 60, None):
        try:
            return call()
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
            if wait is None or isinstance(error, urllib.error.HTTPError) and error.code < 500:
                raise
            time.sleep(wait)


def api(path, token, body=None, method=None):
    """Use the release API without logging authentication."""
    def call():
        with request("https://api.github.com/repos/" + REPO + "/" + path, token=token, data=json.dumps(body).encode() if body is not None else None, method=method) as response:
            return json.load(response) if response.status != 204 else None
    # ponytail: only reads retry here (a retried POST or DELETE can repeat a write); upload() has its own safe retry.
    return retried(call) if body is None and method is None else call()


def release_by_tag(tag, token):
    """Find a release, drafts included: GitHub's by-tag endpoint returns only published ones."""
    page = 1
    while True:
        releases = api("releases?per_page=100&page=" + str(page), token)
        found = [r for r in releases if r["tag_name"] == tag]
        if found or len(releases) < 100:
            return found[0] if found else None
        page += 1


# The workflows a push to dev runs, which test a release's commit: release.yml repeats only part of their tests.
DEV_CI = ("ci.yml", "macos.yml", "backend-builds.yml")
# A push to dev that changes only these runs no macos.yml or backend-builds.yml: their paths-ignore lists.
DOCS_ONLY = re.compile(r"[^/]+\.md|docs/.*|LICENSE|NOTICE|\.github/(ISSUE_TEMPLATE/.*|PULL_REQUEST_TEMPLATE\.md)")


class Pending(ValueError):
    """A dev CI run of the tagged commit has not finished yet."""


class NoRun(ValueError):
    """No dev CI run vouches for the tagged commit; one of a push just made may not be listed yet."""


def on_dev(version, token):
    """The tag's commit, refused unless it is on dev: only a commit there was reviewed and ran dev's CI."""
    sha = api("commits/v" + version, token)["sha"]
    if api(f"compare/{sha}...dev", token)["status"] not in ("ahead", "identical"):
        raise ValueError(f"v{version} ({sha[:12]}) is not on dev: merge it there and tag a commit of dev")
    return sha


def docs_only(diff):
    """Whether a compare answer moves forward and changes only docs; GitHub lists at most 300 files."""
    files = diff.get("files", [])
    return diff["status"] in ("ahead", "identical") and len(files) < 300 and all(
        DOCS_ONLY.fullmatch(f["filename"]) and DOCS_ONLY.fullmatch(f.get("previous_filename", f["filename"])) for f in files)


def dev_ci(version, token, stage="draft"):
    """Refuse a tag whose commit is not on dev or whose push to dev did not pass every DEV_CI workflow.

    A workflow that a docs-only push skipped needs a green run on an earlier dev commit since which only
    docs changed. Returns one line per workflow naming the run that vouches for it. A run that ended badly
    is reported before one that is missing, and that before one still going; `stage` is where the message
    says to resume the release."""
    sha = on_dev(version, token)
    resume = f"then resume with: gh workflow run release.yml -f tag=v{version} -f from={stage}"
    lines, missing, pending = [], None, None

    def going(workflow, run):
        return Pending(f"{workflow} is still running on {run['head_sha'][:12]}, {run['html_url']}: wait until it is green, {resume}")

    for workflow in DEV_CI:
        path = f"actions/workflows/{workflow}/runs?branch=dev&event=push"
        runs = api(f"{path}&head_sha={sha}&per_page=20", token)["workflow_runs"]
        if runs:
            run = max(runs, key=lambda found: found["run_number"])
            if run["status"] != "completed":
                pending = pending or going(workflow, run)
                continue
            if run["conclusion"] != "success":
                # Later pushes to dev cancel a run that still waits for its turn: it has no failed job.
                again = f"gh run rerun {run['id']}" + ("" if run["conclusion"] == "cancelled" else " --failed")
                raise ValueError(f"{workflow} ended as {run['conclusion']} on {sha[:12]}, {run['html_url']}: fix dev and tag a new commit, "
                                 f"or if the commit was not at fault, run '{again}' until it is green, {resume}")
            lines.append(f"{workflow}: {run['html_url']}")
            continue
        for run in api(f"{path}&status=success&per_page=30", token)["workflow_runs"]:
            if docs_only(api(f"compare/{run['head_sha']}...{sha}", token)):
                lines.append(f"{workflow}: {run['html_url']} (only docs changed since {run['head_sha'][:12]})")
                break
        else:
            # The commit before a docs-only one may have been pushed just before it.
            for run in api(f"{path}&per_page=30", token)["workflow_runs"]:
                if run["status"] != "completed" and docs_only(api(f"compare/{run['head_sha']}...{sha}", token)):
                    pending = pending or going(workflow, run)
                    break
            else:
                missing = missing or NoRun(f"{workflow} has no green run of a push to dev for {sha[:12]}: wait for it or fix dev, {resume}")
    if missing or pending:
        raise missing or pending
    return lines


def dev_ci_so_far(version, token, stage):
    """dev_ci() before the builds: a run that ended badly stops the release here, not in its last job hours
    later. That job waits for the runs still going, which this returns a line about."""
    try:
        return "\n".join(dev_ci(version, token, stage))
    except (Pending, NoRun) as unknown:
        return str(unknown).partition(": wait")[0] + "; the draft job checks it again"


def wait_dev_ci(version, token, minutes):
    """dev_ci(), waiting up to `minutes` for runs still going: a tag pushed right after its merge gets
    here before the slowest dev build is done."""
    deadline = time.monotonic() + minutes * 60
    while True:
        try:
            return dev_ci(version, token)
        except Pending as pending:
            if time.monotonic() >= deadline:
                raise
            print(str(pending).partition(": wait")[0] + "; checking again in 2 minutes", flush=True)
            time.sleep(120)


def upload(release, path, token):
    """Replace one draft asset while streaming its bytes. A failed try is repeated from the release's
    current assets: it may have deleted the old file already, or left a half-uploaded one in its place."""
    import urllib.parse
    url = release["upload_url"].split("{")[0] + "?name=" + urllib.parse.quote(path.name, safe="")
    assets = release.get("assets", [])
    for wait in (5, 20, 60, None):
        try:
            if assets is None:
                assets = api("releases/" + str(release["id"]), token)["assets"]
            for asset in assets:
                if asset["name"] == path.name:
                    try:
                        api("releases/assets/" + str(asset["id"]), token, method="DELETE")
                    except urllib.error.HTTPError as error:
                        if error.code != 404:  # 404: already gone
                            raise
            with path.open("rb") as stream, request(url, token=token, data=stream, size=path.stat().st_size, method="POST", content_type="application/octet-stream") as response:
                return json.load(response)
        except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as error:
            # 422: an asset of this name exists, such as the half-uploaded one of a lost connection.
            if wait is None or isinstance(error, urllib.error.HTTPError) and error.code < 500 and error.code != 422:
                raise
            assets = None
            time.sleep(wait)


def fetch(url, path, size=None, **kwargs):
    """Download one whole file, retrying as retried() does; without a known `size` the server's Content-Length counts."""
    def call():
        with request(url, **kwargs) as response, path.open("wb") as out:
            length = size if size is not None else int(response.headers["Content-Length"] or -1)
            shutil.copyfileobj(response, out)
        # A connection closed early ends the copy without an error, so the size decides.
        if length not in (-1, path.stat().st_size):
            raise ConnectionError(f"download of {path.name} ended at {path.stat().st_size} of {length} bytes")
    retried(call)


def download(asset, path, token):
    """Download only repository assets without forwarding credentials."""
    if not re.fullmatch(r"https://api\.github\.com/repos/" + re.escape(REPO) + r"/releases/assets/[0-9]+", asset["url"]):
        raise ValueError("asset URL is outside the release repository")
    fetch(asset["url"], path, asset["size"], token=token, accept="application/octet-stream")


def open_draft(version, token, fresh=False):
    """The version's draft, created on first use; the release jobs pass files through its assets."""
    release = release_by_tag("v" + version, token) or api("releases", token, {"tag_name":"v" + version, "name":"v" + version, "draft":True}, method="POST")
    if not release["draft"]:
        raise ValueError("refusing to replace a published release")
    if fresh:
        # A re-tagged version starts over: no file of an earlier run may reach its manifest.
        for asset in release["assets"]:
            api("releases/assets/" + str(asset["id"]), token, method="DELETE")
        release["assets"] = []
    return release


def dependencies(path, windows):
    """Read imports with the native package inspector."""
    if windows:
        return re.findall(r"(?im)^\s+([\w.+-]+\.dll)\s*$", output("dumpbin", "/nologo", "/dependents", path))
    return re.findall(r"\(NEEDED\).*?\[([^]]+)\]", output("readelf", "-d", path))


def runtime_files(binaries, prefix, stage, windows):
    """Copy the transitive vendor library closure and preserve local aliases."""
    candidates = {}
    for path in prefix.rglob("*"):
        if path.is_file():
            candidates.setdefault(path.name.lower() if windows else path.name, path)
    todo = [dep for binary in binaries for dep in dependencies(binary, windows)]
    copied = set()
    while todo:
        name = todo.pop()
        key = name.lower() if windows else name
        if key in copied:
            continue
        source = candidates.get(key)
        if source is None:
            if (windows and (name.lower().startswith(("api-ms-", "ext-ms-")) or (Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32" / name).exists())) or (not windows and SYSTEM_LIBS.fullmatch(name)):
                continue
            raise ValueError("unresolved package dependency: " + name)
        copied.add(key)
        real = source.resolve()
        shutil.copy2(real, stage / real.name)
        if source.name != real.name:
            os.symlink(real.name, stage / source.name)
        todo.extend(dependencies(real, windows))
    if not copied:
        raise ValueError("runtime dependency closure is empty")


def extract_package(path, dest):
    """Validate archive contents before extracting an audit copy."""
    inventory(path)
    with unpacked(path) as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        archive.extractall(dest, filter="data")


def redist(components, target, prefix):
    """Verify each pinned NVIDIA archive before unpacking it."""
    def index():
        with request(f"{CUDA}/redistrib_{CUDA_VERSION}.json") as response:
            return json.load(response)
    upstream = retried(index)
    prefix.mkdir(parents=True, exist_ok=True)
    provenance = []
    windows = "windows" in target
    platform = "windows-x86_64" if windows else "linux-x86_64"
    with tempfile.TemporaryDirectory() as temp:
        for component in components:
            item = upstream[component][platform]
            url = CUDA + "/" + item["relative_path"]
            download = Path(temp) / Path(item["relative_path"]).name
            fetch(url, download)
            if sha(download) != item["sha256"]:
                raise ValueError("NVIDIA redistributable SHA-256 mismatch")
            if windows:
                import zipfile
                with zipfile.ZipFile(download) as archive:
                    archive.extractall(prefix)
            else:
                with tarfile.open(download) as archive:
                    archive.extractall(prefix, filter="data")
            provenance.append({"url":url, "sha256":item["sha256"]})
    return provenance


def runtimes(args):
    """Repackage selected backend libraries from recorded upstream sources."""
    windows = "windows" in args.target
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        binaries = []
        for path in args.archives.glob(f"*-{args.target}-{args.runtimes}-{args.version}.tar.zst"):
            if path.name.startswith(("cli-", "app-")):
                dest = temp / path.name
                extract_package(path, dest)
                binaries.extend(p for p in dest.rglob("*") if p.is_file() and (p.suffix.lower() == ".exe" if windows else os.access(p, os.X_OK)))
        if not binaries:
            raise ValueError("no matching packaged executable for runtime dependency discovery")
        if args.runtimes == "cuda":
            prefix = temp / "cuda"
            components = ("libcublas", "libnvjitlink")
            provenance = redist(components, args.target, prefix)
            stage = temp / "runtime"
            stage.mkdir()
            runtime_files(binaries, prefix, stage, windows)
            # The CUDA EULA lets these libraries ship with an application (its Attachment A); NVIDIA's
            # license text, from the same hash-checked archive, ships beside them.
            for component in components:
                licenses = list(prefix.glob(component + "-*-archive/LICENSE"))
                if len(licenses) != 1:
                    raise ValueError(f"NVIDIA {component} archive has no single LICENSE")
                shutil.copy2(licenses[0], stage / f"{component}-LICENSE.txt")
            emit_runtime(args, "cuda", stage, provenance)
        else:
            if windows or args.image != ROCM:
                raise ValueError("ROCm repackaging requires the pinned Linux image")
            for gfx in json.loads((ROOT / "crates/larch-setup/release/rules.json").read_text())["hip_targets"]:
                stage = temp / gfx
                stage.mkdir()
                # ldd resolves the actual closure inside the pinned image, never the host toolkit.
                resolved = []
                for binary in binaries:
                    text = output("ldd", binary, env=dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/lib:/opt/rocm/lib64"))
                    missing = [n for n in re.findall(r"(?m)^\s*(\S+) => not found", text) if not SYSTEM_LIBS.fullmatch(n)]
                    if missing:
                        raise ValueError("unresolved ROCm dependency: " + ", ".join(missing))
                    resolved.extend(Path(p) for p in re.findall(r"=>\s+(/opt/rocm/\S+)", text))
                if not resolved:
                    raise ValueError("no ROCm dependencies reported by ldd")
                for source in set(resolved):
                    shutil.copy2(source.resolve(), stage / source.resolve().name)
                    if source.name != source.resolve().name:
                        os.symlink(source.resolve().name, stage / source.name)
                for path, dest in blas_libraries(Path("/opt/rocm/lib"), gfx):
                    (stage / dest).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, stage / dest)
                emit_runtime(args, "rocm-" + gfx, stage, [{"image":ROCM}])


def blas_libraries(lib, gfx):
    """rocBLAS and hipBLASLt kernel files for one GPU target with their target-free indexes, as (source, packaged path)."""
    chosen = []
    for name in ("rocblas", "hipblaslt"):
        source = lib / name / "library"
        files = [p for p in source.rglob("*") if p.is_file() and (set(re.findall(r"gfx[0-9]+", p.name)) == {gfx} or (not re.search(r"gfx[0-9]+", p.name) and p.suffix in (".yaml", ".json")))]
        if any(gfx in p.name for p in files):
            chosen.extend((p, Path(name) / "library" / p.relative_to(source)) for p in files)
        # hipBLASLt builds only some targets (not gfx1030 or gfx1102) and rocBLAS calls it only on those;
        # rocBLAS itself, behind hipBLAS, needs kernels for every target.
        elif name == "rocblas":
            raise ValueError("missing rocBLAS library files for " + gfx)
    return chosen


def emit_runtime(args, name, stage, provenance, flavour=None, options=("-19",)):
    """Keep runtime provenance beside its compressed package."""
    stem = f"{name}-{args.target}-{flavour or args.runtimes}-{args.version}"
    pack(stage, args.archives / (stem + ".tar.zst"), options)
    (args.archives / (stem + ".provenance.json")).write_text(json.dumps(provenance, indent=2) + "\n")


def native_binary(path):
    """Whether a file is a Mach-O (thin or universal) or ELF binary: the files macOS signs and loads."""
    with open(path, "rb") as stream:
        return stream.read(4) in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca", b"\x7fELF")


def pinned(url, digest, cache):
    """Download a pinned upstream file once into `cache`, refusing bytes whose SHA-256 differs."""
    path = cache / digest
    if path.is_file() and sha(path) == digest:
        return path
    cache.mkdir(parents=True, exist_ok=True)
    part = cache / (digest + ".part")
    def call():
        with request(url, accept="application/octet-stream") as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
    retried(call)
    if sha(part) != digest:
        part.unlink()
        raise ValueError("upstream SHA-256 mismatch: " + url)
    part.replace(path)
    return path


# What an installed wheel holds that its metadata does not describe, by its RECORD's paths: native libraries
# it bundles (delocate's .dylibs, auditwheel's <name>.libs, any .dylib or versioned .so) and packages it
# vendors (a _vendor or vendor folder).
BUNDLED = re.compile(r"^((?:.*?/)?(?:\.dylibs|[^/]+\.libs)|.*?/_?vendor(?:ed)?/[^/]+)/|^(.*\.dylib|.*\.so(?:\.[0-9]+)+)$")


def bundled(record):
    """The libraries and vendored packages, from the RECORD file at `record`, that an installed wheel
    bundles: a folder of them or a library file each."""
    if not record.is_file():
        return []
    found = (BUNDLED.match(line.rsplit(",", 2)[0]) for line in record.read_text().splitlines())
    return sorted({m.group(1) or m.group(2) for m in found if m})


def declared(meta, reviewed, bundles=()):
    """A package's license as an SPDX expression and None, or None and why there is none: its reviewed entry,
    else what its metadata states. What a wheel bundles (`bundles`), its metadata does not cover, and a
    license classifier this script does not know may contradict the rest: those need a reviewed entry."""
    key = meta["Name"] + "==" + meta["Version"]
    if key in reviewed:
        return reviewed[key], None
    if bundles:
        more = " and " + str(len(bundles) - 3) + " more" if len(bundles) > 3 else ""
        return None, "bundles " + ", ".join(bundles[:3]) + more + ", which its metadata does not cover; review their licenses and add it to readers.toml"
    prefix = "License :: OSI Approved :: "
    # "License :: OSI Approved" alone, the parent of the others, names no license.
    classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License :: ") and c != "License :: OSI Approved"]
    unknown = [c for c in classifiers if c.removeprefix(prefix) not in CLASSIFIERS]
    if unknown:
        return None, "the license classifier " + repr(unknown[0]) + " is not one this script reads; review it and add it to readers.toml"
    if meta.get("License-Expression"):
        return meta["License-Expression"].strip(), None
    if classifiers:
        return " AND ".join(dict.fromkeys(CLASSIFIERS[c.removeprefix(prefix)] for c in classifiers)), None
    text = (meta.get("License") or "").strip()
    if re.fullmatch(r"[A-Za-z0-9.+-]+(?: (?:AND|OR|WITH) [A-Za-z0-9.+-]+)*", text):
        return text, None
    return None, "no license stated; review it and add it to readers.toml"


def unlicensed(expression, allow):
    """The identifiers in an SPDX expression that the allow list does not name."""
    return sorted({t for t in re.split(r"[\s()]+", expression or "") if t and t not in ("AND", "OR", "WITH") and t not in allow})


def license_gate(site, cpython, models, spec, sources=()):
    """Every package, CPython component and model with its license, or a failure naming each one the
    allow list does not cover: the rows of a reader's NOTICES.txt. A `with_source` license passes only for a
    package that `sources` (readers.toml's [[sources]]) pins the source of."""
    allow, reviewed, refused, rows = set(spec["allow"]), spec.get("reviewed", {}), [], []
    copyleft, sourced = set(spec.get("with_source", [])), {p for source in sources for p in source["packages"]}
    expression = " AND ".join(dict.fromkeys(cpython["licenses"] + sorted({l for variants in cpython["build_info"]["extensions"].values() for v in variants for l in v.get("licenses") or []})))
    checked = [("CPython " + cpython["python_version"] + " (python-build-standalone)", expression, None, None)]
    for path in sorted(site.glob("*.dist-info/METADATA")):
        meta = email.message_from_bytes(path.read_bytes())
        checked.append((meta["Name"] + " " + meta["Version"], *declared(meta, reviewed, bundled(path.with_name("RECORD"))), meta["Name"] + "==" + meta["Version"]))
    for repo, revision in models:
        checked.append((repo + " at " + revision, spec["models"].get(repo), None if repo in spec["models"] else "no license stated; review it and add it to readers.toml", None))
    for name, expression, why, key in checked:
        outside = unlicensed(expression, allow)
        if why:
            refused.append(name + ": " + why)
        elif outside and not (key in sourced and set(outside) <= copyleft):
            unsourced = " (pin its source in [[sources]])" if set(outside) <= copyleft else ""
            refused.append(name + ": " + ", ".join(outside) + unsourced)
        else:
            rows.append((name, expression))
    if refused:
        raise ValueError("table reader licenses outside the allow list: " + "; ".join(refused))
    return rows


def table_reader(name, reader, target, home, cache, pins):
    """Install one reader in `home`: its own Python, its locked packages, compiled once, its launcher and its
    models; returns its provenance and its NOTICES.txt rows."""
    python, licenses = pins["python"], pins["licenses"]
    source = python["targets"][target]
    version = ".".join(python["version"].split(".")[:2])
    archive = pinned(source["url"], source["sha256"], cache)
    full = pinned(source["full_url"], source["full_sha256"], cache)
    with tempfile.TemporaryDirectory() as temp:
        with tarfile.open(archive) as stream:
            stream.extractall(temp, filter="data")
        home.mkdir(parents=True)
        shutil.move(Path(temp) / "python", home / "venv")
        with unpacked(full) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
            for entry in tar:
                if entry.name == "python/PYTHON.json" or entry.name.startswith("python/licenses/") and entry.isfile():
                    tar.extract(entry, temp, filter="data")
        cpython = json.loads((Path(temp) / "python/PYTHON.json").read_text())
        shutil.copytree(Path(temp) / "python/licenses", home / "venv/licenses")
    bin_dir = home / "venv/bin"
    exe = bin_dir / ("python" + version)
    lock = TABLES / f"{name}-{target}.txt"
    run(exe, "-I", "-m", "pip", "install", "--no-deps", "--require-hashes", "--only-binary=:all:", "--no-compile", "--disable-pip-version-check", "--no-warn-script-location", "--quiet", "-r", lock)
    # pip's scripts start with this build's absolute path, and so do CPython's own: keep only the
    # interpreter and the links to it, and add one launcher that finds the interpreter beside itself,
    # isolated from the user's Python settings (-I) and writing nothing into the folder (-B).
    for path in sorted(bin_dir.iterdir()):
        if not (path.resolve().parent == bin_dir.resolve() and path.resolve().is_file() and native_binary(path.resolve())):
            path.unlink()
    module, _, function = reader["entry"].partition(":")
    launcher = bin_dir / reader["command"]
    launcher.write_text(f"""#!/bin/sh
# Larch's launcher for {reader["command"]}: this folder's own Python, which reads no Python settings of the
# user's and writes nothing here. setup installs it (larch-setup tables get); Larch runs it.
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
exec "$here/python{version}" -I -B -c 'import sys; from {module} import {function}; sys.argv[0] = "{reader["command"]}"; sys.exit({function}())' "$@"
""")
    launcher.chmod(0o755)
    # Compiled once here, with hashes Python does not check against the files, so a first run compiles
    # nothing and no run writes into the installed folder.
    exclude = ["-x", reader["uncompiled"]] if reader.get("uncompiled") else []
    run(exe, "-I", "-m", "compileall", "-q", "-j", "0", "--invalidation-mode", "unchecked-hash", *exclude, home / "venv/lib" / ("python" + version))
    provenance = [{"url":source["url"], "sha256":source["sha256"]}, {"url":source["full_url"], "sha256":source["full_sha256"]}, {"lock":lock.relative_to(ROOT).as_posix(), "sha256":sha(lock)}]
    models = []
    for model in reader["models"]:
        url = f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{model['file']}"
        path = pinned(url, model["sha256"], cache)
        if path.stat().st_size != model["size"]:
            raise ValueError("model file size differs from its pin: " + url)
        dest = home / "models" / relative(model["dest"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        provenance.append({"url":url, "sha256":model["sha256"]})
        if (model["repo"], model["revision"]) not in models:
            models.append((model["repo"], model["revision"]))
    site = home / "venv/lib" / ("python" + version) / "site-packages"
    rows = license_gate(site, cpython, models, licenses, pins.get("sources", []))
    installed = {(meta := email.message_from_bytes(m.read_bytes()))["Name"] + "==" + meta["Version"] for m in site.glob("*.dist-info/METADATA")}
    sourced = [s for s in pins.get("sources", []) if installed & set(s["packages"])]
    copyleft = "" if not sourced else f"""Libraries some packages bundle are under the LGPL or the GPL: dynamic libraries that can be replaced, in
each package's .dylibs folder, or Python files it vendors. Their source, as those packages were built from it,
is attached to the same Larch release as this package:
""" + "".join(f"  tables-source-{s['file']}: {s['name']} ({s['url']})\n" for s in sourced)
    if any(p.startswith("opencv-python-headless==") for p in installed):
        copyleft += "FFmpeg's build options are the configure line in cv2/.dylibs/libavutil, as printed by `strings`.\n"
    loose = "" if "torchvision==0.29.2" not in installed else """torchvision's wheel bundles libpng, libjpeg-turbo, zlib and libwebp in torchvision/.dylibs without their license
texts: the same libraries' texts are in site-packages/pillow-13.0.0.dist-info/licenses/LICENSE, and the LLVM
license of its libc++ is in site-packages/torch-2.16.0.dist-info/licenses/third_party/llvm-openmp/LICENSE.txt.
"""
    (home / "NOTICES.txt").write_text(f"""{name} for Larch's PDF table reading, as Larch's release packages it ({TABLES.relative_to(ROOT).as_posix()}).
Each package's own license is in venv/lib/python{version}/site-packages/<package>.dist-info, CPython's and
those of what it links in are in venv/licenses, and each model's is in its model card under models.
{copyleft}{loose}
""" + "".join(f"{row}: {expression}\n" for row, expression in rows))
    return provenance


def tables(args):
    """Package the PDF table readers (Docling and the tiny models of Indra OCR) as the `tables` runtime
    setup offers: one archive holding the license files, the readers as a nested archive (payload.tar.zst),
    whose tens of thousands of files would outgrow the signed manifest's size limit, and that archive's
    inventory (payload.json), which setup checks each file against."""
    pins = tomllib.loads((TABLES / "readers.toml").read_text())
    if args.target not in pins["python"]["targets"]:
        raise ValueError("no table reader pins for " + args.target)
    macos = "apple" in args.target
    if macos != (sys.platform == "darwin"):
        raise ValueError("build the table readers on their own platform: macOS signs and loads them there")
    cache = args.archives.parent / (args.archives.name + "-tables-cache")
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        payload = temp / "payload"
        provenance = []
        for name, reader in pins["readers"].items():
            provenance += table_reader(name, reader, args.target, payload / name, cache, pins)
        if macos:
            # Ad-hoc, as the app is: every Mach-O file, which arm64 macOS refuses to load unsigned.
            binaries = [p for p in sorted(payload.rglob("*")) if p.is_file() and not p.is_symlink() and native_binary(p)]
            for start in range(0, len(binaries), 200):
                run("codesign", "--force", "--sign", "-", *binaries[start:start + 200])
        outer = temp / "tables"
        files = pack(payload, outer / "payload.tar.zst", ("-19", "-T0"))
        (outer / "payload.json").write_text(json.dumps([list(f) for f in files]) + "\n")
        notices(outer)
        # The payload is compressed already: a fast level costs nothing in size.
        emit_runtime(args, "tables", outer, provenance, "cpu", ("-3",))
    # Beside the package, for the release to attach: the source its LGPL and GPL libraries were built from.
    for source in pins.get("sources", []):
        path = pinned(source["url"], source["sha256"], cache)
        if path.stat().st_size != source["size"]:
            raise ValueError("source size differs from its pin: " + source["url"])
        shutil.copyfile(path, args.archives / ("tables-source-" + source["file"]))


def payload_size(path):
    """The bytes the nested payload of the tables archive at `path` unpacks to, from its payload.json:
    the manifest signs it, for setup to check the free space before it downloads."""
    with unpacked(path) as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for entry in archive:
            if entry.isfile() and entry.name.removeprefix("./") == "payload.json":
                with archive.extractfile(entry) as content:
                    return sum(size for _, _, size in json.loads(content.read()))
    raise ValueError("tables archive has no payload.json: " + path.name)


def table_payload(stage):
    """Check a tables package's nested archive against the inventory beside it, then unpack it in
    `stage`/payload for the audit."""
    if [list(f) for f in inventory(stage / "payload.tar.zst")] != json.loads((stage / "payload.json").read_text()):
        raise ValueError("tables payload differs from its inventory")
    extract_package(stage / "payload.tar.zst", stage / "payload")
    return stage / "payload"


def audit(args, manifest):
    """Make ABI, architecture, feature and loader checks hard failures."""
    features = None
    audited = {}
    with tempfile.TemporaryDirectory() as temp:
        temp = Path(temp)
        for path in sorted(args.archives.glob("*.tar.zst")):
            match = ARCHIVE.fullmatch(path.name)
            if not match:
                raise ValueError("noncanonical package name")
            component, target, flavour, _ = match.groups()
            native = ("windows" in target) == (os.name == "nt") and ("apple" in target) == (sys.platform == "darwin")
            if not native:
                continue
            if component == "tables" and "apple" not in target:
                raise ValueError("only the macOS table readers have audit rules")
            audited[path.name] = sha(path)
            stage = temp / (target + "-" + flavour) / component
            extract_package(path, stage)
            if component == "tables":
                table_payload(stage)
        for group in temp.iterdir():
            missing = missing_notices(group)
            if missing:
                raise ValueError("package is missing licence files: " + ", ".join(missing))
            if sys.platform == "darwin" and (group / "app/Contents").is_dir():
                run("codesign", "-v", group / "app")
            readers = group / "tables/payload"
            if readers.is_dir():
                # Each reader starts from where it was unpacked, not where it was built, with no Python
                # or developer tools on PATH, as on a Mac that has only the app.
                for name, reader in tomllib.loads((TABLES / "readers.toml").read_text())["readers"].items():
                    env = {"PATH":"/usr/bin:/bin", "HOME":str(group), "TMPDIR":str(group), "HF_HUB_OFFLINE":"1"}
                    if not output(readers / name / "venv/bin" / reader["command"], *reader["version"], env=env).strip():
                        raise ValueError("table reader printed no version: " + name)
            windows = "windows" in group.name
            for path in group.rglob("*"):
                if not path.is_file() or path.is_symlink():
                    continue
                if windows and path.suffix.lower() in (".exe", ".dll"):
                    deps = dependencies(path, True)
                    if any(re.match(r"(?i)(vcruntime140|msvcp140)", d) for d in deps):
                        raise ValueError("dynamic MSVC CRT import: " + path.name)
                elif sys.platform == "darwin" and (native_binary(path) if path.relative_to(group).parts[0] == "tables" else os.access(path, os.X_OK)):
                    # The table readers hold executable scripts (their launchers, some packages' files)
                    # and libraries without the execute bit: what macOS checks there is every Mach-O file.
                    run("codesign", "-v", path)
                    if path.name == "larch-setup":
                        load = output("otool", "-l", path)
                        minimum = re.findall(r"\bminos\s+([0-9.]+)", load)
                        if not minimum or any(tuple(map(int, v.split("."))) > (11, 0, 0) for v in minimum):
                            raise ValueError("setup deployment floor exceeds macOS 11")
                elif sys.platform.startswith("linux") and (os.access(path, os.X_OK) or ".so" in path.name):
                    if path.name == "larch-setup":
                        if "(NEEDED)" in output("readelf", "-d", path):
                            raise ValueError("Linux setup must be static")
                        if output(path, "--version").split()[1] != args.version:
                            raise ValueError("setup version mismatch")
                        continue
                    text = output("objdump", "-T", path)
                    for symbol, key in (("GLIBC_", "glibc_min"), ("GLIBCXX_", "glibcxx_min")):
                        versions = re.findall(re.escape(symbol) + r"([0-9]+(?:\.[0-9]+)+)", text)
                        if versions:
                            maximum = max(versions + [manifest["floors"][key]], key=lambda v: tuple(map(int, v.split("."))))
                            manifest["floors"][key] = maximum
                    if path.name in ("larch", "larch-agent", "larch-desktop"):
                        dynamic = output("readelf", "-d", path)
                        flavour = group.name.rsplit("-", 1)[1]
                        expected = "$ORIGIN" + (":$ORIGIN/../cuda" if flavour == "cuda" else "".join(":$ORIGIN/../rocm-" + g for g in manifest["hip_targets"]) if flavour == "hip" else "")
                        if not re.search(r"\(RPATH\).*?\[" + re.escape(expected) + r"\]", dynamic):
                            raise ValueError("missing expected DT_RPATH: " + path.name)
            cli = group / "cli" / ("larch.exe" if windows else "larch")
            if not cli.exists():
                continue
            flavour = group.name.rsplit("-", 1)[1]
            if windows:
                runtime = group / ("cuda" if flavour == "cuda" else "rocm-gfx1100")
                for dll in runtime.glob("*.dll"):
                    for name in ("cli", "app"):
                        if (group / name).is_dir():
                            shutil.copy2(dll, group / name / dll.name)
            if flavour == "cuda":
                listing = output("cuobjdump", "--list-elf", "--list-ptx", cli)
                if any(not re.search(r"ELF file.*\." + sm + r"\.cubin", listing) for sm in ("sm_86", "sm_89", "sm_120")) or not re.search(r"PTX file.*\.sm_120\.ptx", listing):
                    raise ValueError("CUDA SASS/PTX architecture gate failed")
            elif flavour == "hip":
                fatbin = group / "hip-fatbin"
                run("llvm-objcopy", "--dump-section=.hip_fatbin=" + str(fatbin), cli)
                listing = output("clang-offload-bundler", "--list", "--type=o", "--input=" + str(fatbin))
                if any(not re.search(r"--" + gfx + r"(?::|$)", listing, re.M) for gfx in manifest["hip_targets"]):
                    raise ValueError("HIP target gate failed")
            env = dict(os.environ)
            env["PATH"] = os.pathsep.join(p for p in os.get_exec_path() if not re.search(r"(?i)cuda|rocm", p))
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("DYLD_LIBRARY_PATH", None)
            env["LARCH_INSTALL_ROOT"] = str(group)
            version = output(cli, "--version", env=env).split()
            if len(version) < 2 or version[1] != args.version:
                raise ValueError("packaged version mismatch without toolkit PATH")
            current = sorted(json.loads(output(cli, "info", "--json", env=env))["features"])
            if features is None:
                features = current
            elif current != features:
                raise ValueError("cargo features differ across packaged flavours")
    return features, audited


def assemble(args):
    # ponytail: schema 1 works from 0.0.0; raise min_setup when a newer installer contract is used.
    """Require native package audits before uploading an unsigned draft."""
    rules = json.loads((ROOT / "crates/larch-setup/release/rules.json").read_text())
    manifest = dict(rules, schema=1, min_setup="0.0.0", version=args.version, channel=args.channel, components={}, runtimes={}, gated=[], models=[])
    for path in sorted(args.archives.glob("*.tar.zst")):
        match = ARCHIVE.fullmatch(path.name)
        if not match:
            raise ValueError("noncanonical archive filename")
        name, target, flavour, version = match.groups()
        if version != args.version:
            raise ValueError("archive version differs from release version")
        item = {"url":f"https://github.com/{REPO}/releases/download/v{args.version}/{path.name}", "sha256":sha(path), "size":path.stat().st_size, "files":inventory(path)}
        table = "components" if name in ("cli", "app", "setup") else "runtimes"
        if table == "runtimes":
            provenance = path.with_name(path.name.removesuffix(".tar.zst") + ".provenance.json")
            item["provenance"] = json.dumps(json.loads(provenance.read_text()), separators=(",", ":"))
        if name == "tables":
            item["unpacked"] = payload_size(path)
        manifest[table].setdefault(name, {})[target + "-" + flavour] = item
    if not manifest["components"]:
        raise ValueError("no component archives")
    for alias, model in tomllib.loads((ROOT / "bench/models.toml").read_text()).items():
        if "catalog" in model.get("use", []):
            # larch-setup refuses an unpinned revision at download time; refuse it here, before signing.
            if not re.fullmatch(r"[0-9a-f]{40}", model["revision"]) or model["display"] in ("", alias):
                raise ValueError(f"catalog model {alias} needs a pinned revision and a display name")
            manifest["models"].append({k:model[k] for k in ("display", "repo", "file", "revision", "sha256", "size", "min_mem_gb", "gpu_gb")} | {"license_url":model["license_url"].format(repo=model["repo"], revision=model["revision"])})
    if args.audit:
        manifest["features"], packages = audit(args, manifest)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps({"packages":packages, "features":manifest["features"], "floors":manifest["floors"]}, indent=2) + "\n")
    if args.reports:
        audited, features = {}, None
        for path in sorted(args.reports.glob("*.json")):
            report = json.loads(path.read_text())
            for name, digest in report["packages"].items():
                if name in audited and audited[name] != digest:
                    raise ValueError("conflicting package audit reports")
                audited[name] = digest
            current = report["features"]
            if not isinstance(current, list) or any(not isinstance(f, str) for f in current):
                raise ValueError("invalid package features report")
            if features is not None and features != current:
                raise ValueError("cargo features differ across platforms")
            features = current
            for key in ("glibc_min", "glibcxx_min"):
                manifest["floors"][key] = max(manifest["floors"][key], report["floors"][key], key=lambda v: tuple(map(int, v.split("."))))
        for path in args.archives.glob("*.tar.zst"):
            if audited.get(path.name) != sha(path):
                raise ValueError("package has no matching native audit report: " + path.name)
        manifest["features"] = features
    if args.upload:
        if not args.reports:
            raise ValueError("native audit reports are required before draft upload")
        for target, flavours in manifest["flavours"].items():
            if target + "-cpu" not in manifest["components"].get("setup", {}):
                raise ValueError("missing setup package")
            for flavour in flavours:
                for component in ("cli", "app"):
                    if target + "-" + flavour not in manifest["components"].get(component, {}):
                        raise ValueError("missing declared component flavour")
                names = ["cuda"] if flavour == "cuda" else ["rocm-" + gfx for gfx in manifest["hip_targets"]] if flavour == "hip" else []
                for name in names:
                    if target + "-" + flavour not in manifest["runtimes"].get(name, {}):
                        raise ValueError("missing declared runtime flavour")
            if target in TABLE_TARGETS:
                # The readers and, beside them, the source their release must offer (readers.toml).
                if target + "-cpu" not in manifest["runtimes"].get("tables", {}):
                    raise ValueError("missing the table readers package")
                for source in tomllib.loads((TABLES / "readers.toml").read_text()).get("sources", []):
                    if not (args.archives / ("tables-source-" + source["file"])).is_file():
                        raise ValueError("missing the table readers' source: tables-source-" + source["file"])
            suffix = ".exe" if "windows" in target else ""
            # The Mac's window ships as a disk image, which only a Mac can open: release-sign compares it.
            for binary, label in [("larch-setup", "bootstrap executable")] + ([] if "apple" in target else [("larch-installer", "installer window")]):
                raw = args.archives / (binary + "-" + target + suffix)
                if not raw.is_file():
                    raise ValueError("missing " + label)
                if (binary + suffix, sha(raw), raw.stat().st_size) not in manifest["components"]["setup"][target + "-cpu"]["files"]:
                    raise ValueError(label + " differs from audited setup package")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(manifest, indent=2) + "\n"
    if len(encoded.encode()) > 8 * 1024 * 1024:
        raise ValueError("manifest exceeds setup metadata limit")
    args.output.write_text(encoded)
    if args.upload:
        token = os.environ["RELEASES_WRITE"]
        release = open_draft(args.version, token)
        staged = {(a["name"], a["size"]) for a in release["assets"] if a["state"] == "uploaded"}
        upload(release, args.output, token)
        for path in sorted(args.archives.iterdir()):
            if path.is_file() and (path.name.endswith((".tar.zst", ".provenance.json")) or path.name.startswith(("larch-setup-", "larch-installer-"))) and (path.name, path.stat().st_size) not in staged:
                upload(release, path, token)
    return manifest


def main():
    """Dispatch local release preparation tools."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--channel", default="stable")
    parser.add_argument("--archives", type=Path, default=ROOT / "dist")
    parser.add_argument("--output", type=Path, default=ROOT / "dist/manifest.json")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--build", choices=TARGETS)
    parser.add_argument("--flavour", choices=("cpu", "cuda", "hip", "metal"), default="cpu")
    parser.add_argument("--setup-only", action="store_true")
    parser.add_argument("--runtimes", choices=("cuda", "hip"))
    parser.add_argument("--tables", action="store_true", help="package the PDF table readers for --target")
    parser.add_argument("--cuda-tools", type=Path)
    parser.add_argument("--target", choices=TARGETS, default=TARGETS[0])
    parser.add_argument("--image")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--open-draft", action="store_true")
    parser.add_argument("--stage", type=Path, nargs="+")
    parser.add_argument("--unstage", action="store_true")
    parser.add_argument("--on-dev", action="store_true", help="refuse a tag whose commit is not on dev, or already failed dev's CI")
    parser.add_argument("--from", dest="stage", default="build", help="with --on-dev: the stage this release run starts from")
    parser.add_argument("--dev-ci", type=int, metavar="MINUTES", help="refuse a tag whose commit did not pass dev's CI, waiting this long for runs still going")
    args = parser.parse_args()
    if not valid_version(args.version) or not re.fullmatch(r"[A-Za-z0-9_-]+", args.channel):
        parser.error("invalid version or channel")
    if args.cuda_tools:
        redist(("cuda_cuobjdump",), args.target, args.cuda_tools)
    elif args.prepare:
        prepare(args.version)
    elif args.build:
        build(args)
    elif args.runtimes:
        runtimes(args)
    elif args.on_dev:
        print(dev_ci_so_far(args.version, os.environ["RELEASES_WRITE"], args.stage))
    elif args.dev_ci is not None:
        print("\n".join(wait_dev_ci(args.version, os.environ["RELEASES_WRITE"], args.dev_ci)))
    elif args.tables:
        tables(args)
    elif args.open_draft:
        open_draft(args.version, os.environ["RELEASES_WRITE"], fresh=True)
    elif args.stage:
        # Release assets, not Actions artifacts: one release's runtimes outgrow the artifact quota.
        release = open_draft(args.version, os.environ["RELEASES_WRITE"])
        for path in args.stage:
            upload(release, path, os.environ["RELEASES_WRITE"])
    elif args.unstage:
        args.archives.mkdir(parents=True, exist_ok=True)
        for asset in open_draft(args.version, os.environ["RELEASES_WRITE"])["assets"]:
            # A job not in this one's needs may still be uploading.
            if asset["state"] == "uploaded":
                download(asset, args.archives / Path(asset["name"]).name, os.environ["RELEASES_WRITE"])
    else:
        assemble(args)


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        # Do not print authenticated requests, response bodies, tokens or command environments.
        print("release packaging failed: " + str(error).replace("\n", " ")[:1024], file=sys.stderr)
        sys.exit(1)
