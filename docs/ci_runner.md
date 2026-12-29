# The self-hosted runner of CI tier 3

Tier 3 (`.github/workflows/ci-sim.yml`, `docs/future_work.md` §3) runs on the
development machine: it needs the functional simulator, Vivado's xsim and the
models, which a hosted runner does not have. It runs only when started by hand
(Actions → CI sim → Run workflow) on `main`.

The repository is public. A pull request may add a workflow that names the
self-hosted runner, so:

- the runner runs as its own user, `sa-ci`, which cannot read the developer's
  credentials (`~/.ssh`, `~/.config/gh` are mode 700 / 600) or write to the
  development tree;
- Settings → Actions → General → "Approval for running fork pull request
  workflows from contributors": **Require approval for all external
  contributors**;
- stop the runner when it is not needed (`sudo ./svc.sh stop`); a run started
  meanwhile waits in the queue for up to 24 hours.

## Setup (once, with sudo)

1. The user, its directory and the model:
   ```
   sudo useradd -m -s /bin/bash sa-ci
   sudo -u sa-ci mkdir -p /home/sa-ci/sa-ci/llm_cache
   sudo cp -r build/llm_cache/SmolLM2-135M-W8A8 /home/sa-ci/sa-ci/llm_cache/
   sudo chown -R sa-ci: /home/sa-ci/sa-ci
   ```
2. A registration token (valid for an hour), from Settings → Actions → Runners
   → New self-hosted runner, or:
   ```
   gh api -X POST repos/jonathansong/Torch2RISCV-accelerator/actions/runners/registration-token -q .token
   ```
3. The runner (version from https://github.com/actions/runner/releases; check the
   archive's SHA-256 against the release page):
   ```
   sudo -iu sa-ci
   mkdir actions-runner && cd actions-runner
   curl -fLo runner.tgz https://github.com/actions/runner/releases/download/v2.339.1/actions-runner-linux-x64-2.339.1.tar.gz
   sha256sum runner.tgz
   tar xzf runner.tgz
   ./config.sh --unattended --url https://github.com/jonathansong/Torch2RISCV-accelerator \
     --token <TOKEN> --name dev-machine --labels sa-tier3
   exit
   ```
4. As a service (starts at boot):
   ```
   cd /home/sa-ci/actions-runner
   sudo ./svc.sh install sa-ci
   sudo ./svc.sh start
   ```

## What a run uses

- Under `/home/sa-ci/sa-ci`: the IREE tree of the pin (`iree-v3.14.0`: sources, the
  compiler build, the host runtime), the venv (`venv`, recreated when
  `compiler/requirements-main.txt` changes), the model (`llm_cache`), the outputs of
  the last run (`out`); ccache in `/home/sa-ci/.cache/ccache` (up to 10 GB). About
  50 GB in all.
- The system's clang 18, lld, ninja, ccache, CMake; Vivado 2024.1 (read only, at
  the path `ci_tier3.sh` defaults to); Python 3.13 from `actions/setup-python`.
- 8 compile jobs, 1 link job. The first run builds the compiler cold (about 1.5 h
  on 8 jobs); later runs rebuild only what changed.

The same steps run locally, in the development tree, with
`compiler/scripts/ci_tier3.sh` (default: build lit golden rtl e2e dispatch).
