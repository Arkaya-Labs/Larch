# Releasing

This is the full sequence for one release, from tag to public install command. The builds run in
CI; the signing runs on a maintainer's machine with the offline key. The draft stays private until
`release-sign candidate`, which makes it a **public prerelease**: anyone can download the candidate
files from then on, though nothing installs them without `--channel candidate`. `release-sign
publish` then promotes the same files to the stable channel. Do not run `candidate` while a release
must stay secret.

The release repository is named in one place per file: `REPO` in `scripts/release-manifest.py` (which
`scripts/release-sign` imports) and `repo` at the top of `scripts/install.sh` and
`scripts/install.ps1`. A rename of the project or the organization changes those three lines and the
URLs in this file.

## One-time setup (maintainers with admin rights)

Do these once, before the first release. They are repository settings, so a PR cannot do them.

1. **Signing keys.** `crates/larch-setup/src/keys.rs` holds the public half of the offline primary
   and backup minisign keys. The signer needs the primary secret key on the signing machine. Keep both
   secret keys offline and never put them in CI. `release-sign` refuses to sign if a key in that file
   is a `TEST ONLY` key, or if the two keys are the same.
2. **Release repository.** This repository, `Arkaya-Labs/Larch`, holds the archives, manifests and
   the `channels` branch: each release is a draft release of the source repository itself, not of a
   separate releases repository. It must be public so the install scripts work without a token.
   `release.yml` stops at its first job in any other repository (a fork or a rename), because the
   workflow token can write only to the repository it runs in.
3. **Token for the signing machine.** CI needs no secret: every job stages its files on the draft
   with the workflow's own token. The signing steps below read a token from `RELEASES_WRITE`: a
   fine-grained token with contents read and write on this repository only, kept on the signing
   machine and never stored in the repository.
4. **`release` environment.** The first job of `release.yml` uses the environment `release`, so a
   required reviewer on it holds every release run until someone approves. It has no reviewer today: a
   pushed tag or a manual run starts building at once. To add one: Settings > Environments > `release` >
   Required reviewers, name the people, save the protection rules.
5. **Runners.** Every release job runs on a GitHub-hosted runner, none of which has a GPU. The
   GPU tests, model parity and the Metal device check are the gates in step 4, run by hand on
   GPU machines.
6. **After the source repository goes public:** turn on private vulnerability reporting
   (Settings > Advanced Security) and restrict who can push `v*` tags (Settings > Rules > Rulesets).
   Protect `dev` and `main` with a ruleset: one approving review, and these required status checks,
   which are the job names in `ci.yml`: `check (ubuntu-24.04)`, `check (windows-2025)` and
   `check (macos-26)`. On a PR, the backend workflow runs only when its paths change or the PR has
   the `ci:kernels` label, and the macOS workflow leaves the Rust tests to `ci.yml`, so they are not
   required checks.

## Release steps

Use `X.Y.Z` for the version. Run the local steps from a checkout of the tagged commit that has the tag
itself (`git fetch --tags`, with `--force` if the tag was moved): `release-sign` ships the tag's install
scripts, and refuses a tag that is not the one on GitHub.

1. **Tag.** On a commit of `dev` (usually its tip). `release.yml` refuses a tag that is not on `dev`, or
   whose push to `dev` did not pass `ci`, `macos` and `backend-builds` (for a commit that changed only
   docs, the last commit before it that changed more). Its first job refuses a run that has already
   failed or was cancelled. You can tag right after a merge: the last job waits up to 3 hours for the
   runs still going. Merge nothing else into `dev` until all three have started: a later push cancels a
   run that still waits for its turn, and the release then needs that run again.

   ```sh
   git tag -a vX.Y.Z -m vX.Y.Z && git push origin vX.Y.Z
   ```

2. **Wait for the draft.** The tag starts `release.yml` (approve the run first if the `release`
   environment has a required reviewer, setup step 4). It builds every declared flavour, audits the
   archives and leaves a draft release on the release repository with an unsigned `manifest.json`. If a
   stage fails after a fix on `dev`, re-run from that stage with the workflow's `from` input instead of
   re-tagging. If a job refuses because of `dev`'s CI, its error names the run, and the command that
   resumes the release once that run is green. If it failed because of the commit, fix `dev` and tag a
   new commit.
3. **Sign the candidate.**

   ```sh
   export RELEASES_WRITE=...   # the signing machine's token from setup step 3
   scripts/release-sign candidate --version X.Y.Z --secret-key /path/to/primary.key
   ```

   This checks every archive against the manifest, signs it for the `candidate` channel, uploads the
   install scripts and turns the draft into a public prerelease. Only testers who ask for
   `--channel candidate` install it, but the files are public.
4. **Run the gates.** On each gate machine, install from the candidate channel:

   ```sh
   curl -fsSL https://github.com/Arkaya-Labs/Larch/releases/download/vX.Y.Z/install.sh | bash -s -- --channel candidate
   ```

   On Windows: `& ([scriptblock]::Create((irm https://github.com/Arkaya-Labs/Larch/releases/download/vX.Y.Z/install.ps1))) --channel candidate`.

   The `clean-macos` gate also installs from the disk image, the way most Mac users will, in a
   separate fresh macOS user account. Larch Setup opened from Finder installs the `stable` channel
   unless `LARCH_SETUP_CHANNEL` says otherwise. Without that variable it can install the previous
   release and the check passes on the wrong bytes. So:

   ```sh
   launchctl setenv LARCH_SETUP_CHANNEL candidate   # apps opened from Finder from now on see it
   ```

   Then download `larch-installer-aarch64-apple-darwin.dmg` from the vX.Y.Z release page in Safari,
   open it, double-click Larch Setup, allow it under System Settings > Privacy & Security > Open
   Anyway, and install. Check what was installed, then clear the variable:

   ```sh
   larch-setup status        # in a new terminal: Channel: candidate; every component at X.Y.Z
   xattr -p com.apple.quarantine ~/Applications/Larch.app   # must say "No such xattr"
   launchctl unsetenv LARCH_SETUP_CHANNEL
   ```

   Open Larch from Applications: it must start with no Gatekeeper prompt.
   The gates are listed in `GATES` in `scripts/release-sign`. CI has no GPU, so these are the only
   GPU checks: each GPU parity gate runs the model on the GPU, and the Metal gate also needs
   `larch info` to name the Metal device. The CPU chat and the clean-machine install, update and
   uninstall gate of every target the release builds are required. A GPU flavour ships only if its
   parity gates and the update-with-the-app-open gate pass; otherwise it is left out of this release.
   CUDA needs only `cuda-5070ti`: the 4060 and 3050 gates are recorded when those cards are at hand,
   but RTX 30 and 40 cards get CUDA without them.
   Answer no to the gates of targets and flavours the release does not build.

   **Which platforms a release builds.** The `flavours` table in
   `crates/larch-setup/release/rules.json` lists each target and its flavours. `release.yml` builds
   only those, the manifest declares only those, and `release-sign` requires only their clean-machine
   gates. A target left out has no setup in the channel pointer, so its install script says that
   platform is coming soon. It lists `aarch64-apple-darwin` (CPU and Metal),
   `x86_64-pc-windows-msvc` (CPU and CUDA) and `x86_64-unknown-linux-gnu` (CPU, CUDA and HIP), and HIP ships only if
   `hip-gfx1100-plus` passes.
5. **Record the gates.**

   ```sh
   scripts/release-sign record --version X.Y.Z --gate-record gates/X.Y.Z.md
   ```

   It asks one yes or no question per gate and writes the answers.
6. **Publish.**

   ```sh
   scripts/release-sign publish --version X.Y.Z --gate-record gates/X.Y.Z.md --secret-key /path/to/primary.key
   ```

   This signs the manifest and `SHA256SUMS` for `stable`, uploads them with their signatures, the gate
   record and the install scripts, makes the release public with install and verify notes, then commits
   the channel pointer and the gate record to the `channels` branch.

   The pointer moves last in `candidate` too, so a channel never names files that cannot be downloaded.
   If either command stops part way (a lost connection, a GitHub error), run the same command again: it
   checks and signs everything anew, and a published release is accepted until its channel names it.
   After that, `publish` only says that the version is published already.
   `candidate` and `publish` refuse two things that are usually a mistake:

   - A version its channel already serves, with a different manifest (the tag was moved and built
     again). An update check compares versions only, so a computer that has the first build is never
     offered the second: raise the version instead. For another candidate of the same version, add
     `--replace` and tell the testers to uninstall first.
   - A version older than the one the channel serves. `--allow-older` moves the channel back; new
     installs then get the older version, and existing ones keep what they have.
7. **Check the public install.** On a clean machine, run the install command from the release notes.
   `raw.githubusercontent.com` can serve the old channel pointer for about five minutes after
   publishing; wait and retry before treating that as a failure.

## What a release contains

- One archive per component and flavour, the `larch-setup` bootstrap and the installer window
  (`larch-installer`, a disk image on macOS) for each target, and the CUDA and HIP runtimes.
- On macOS, the PDF table readers setup offers (`tables-aarch64-apple-darwin-cpu-X.Y.Z.tar.zst`),
  which the `tables` job builds from `crates/larch-setup/release/tables/readers.toml`: a
  python-build-standalone CPython per reader, its packages from the hash-pinned lock beside it, and
  its models pinned by revision and SHA-256, each Mach-O file signed ad hoc. The build stops when a
  package's license is not in the allow list there, and the audit runs each reader from where it
  unpacks with no developer tools on `PATH`. To move a version, regenerate the lock with the
  command in its header, update the pins, and review each new license; the build names the ones it
  cannot read, and each wheel that bundles libraries or vendors packages needs a reviewed entry.
  The manifest's entry for the readers also signs the bytes their payload unpacks to, which setup
  checks the free space for before it downloads.
- Beside them, `tables-source-<file>`: the source of each LGPL or GPL library those packages
  bundle (FFmpeg, GEOS, GCC's runtime, autocommand), which `readers.toml`'s `[[sources]]` pins by
  hash and size. The draft step refuses a Mac release without the readers or any of these files.
  They are not in `SHA256SUMS`; their hashes are in `readers.toml` at the release's tag.
- `manifest.json` and `manifest.json.minisig`: the signed list of every file, hash and size. Setup
  checks this signature with the compiled-in key before it installs anything.
- `SHA256SUMS` and `SHA256SUMS.minisig`: the sums of the manifest, the install scripts, the setup
  bootstraps, the installer windows and every archive, signed with the same offline key.
- `install.sh` and `install.ps1` as the tag has them, so each release has a fixed install URL.
- The gate record, also kept at `gates/X.Y.Z.md` on the `channels` branch.

Users can check a download by hand with
`minisign -Vm SHA256SUMS -P <primary key> && sha256sum -c SHA256SUMS --ignore-missing`. Check the
signature first: the sums alone prove nothing, because anyone who can replace an asset can also
replace its line in an unsigned list.
