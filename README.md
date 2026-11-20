# Statistical Learning Harness

A multi-agent harness for supervised statistical modelling on tabular data, built on
[OpenClaw](https://github.com/openclaw/openclaw).

| Agent | Mounts | Role |
|---|---|---|
| `main` (Staty) | `/workspace` (ro), `/io` | Runs the analysis |
| `archivist` | `/io`, `/archive`, `/review` | Manages run files |
| `leakage-reviewer` | `/data` (ro), `/review` | Independent leakage review |

## Project structure

```
.
├── skills/thesis/               # analysis skills (SKILL.md + scripts)
│   ├── scope-check/             #   column scan, task type, run folder
│   ├── validation-design/       #   resampling, test set, tuning plan, metric, folds
│   ├── feature-engineering/     #   optional derived columns
│   ├── leakage-check/           #   leakage screen + blind review
│   ├── regression/              #   model plan, fitting, diagnostics, choice
│   ├── classification/          #   same, for class outcomes
│   └── run-report/              #   structured report
├── workspace/                   # Staty's startup files (AGENTS.md, SOUL.md, ...)
├── workspace-archivist/         # archivist startup file + skill
├── workspace-leakage-reviewer/  # reviewer startup file + skill
├── docker-image/                # Dockerfiles + pinned library versions
├── tools/run_notebook.py        # runs # %% scripts as notebooks inside the sandbox
├── openclaw.patch.json5         # OpenClaw configuration (template)
├── io/                          # run output (runtime)
├── runs-archive/                # archived runs (runtime)
└── leakage-review/              # reviewer output (runtime)
```

## Installation

`<OPENCLAW_DIR>` below is OpenClaw's state directory (default `~/.openclaw`).

### 1. Prerequisites

- [OpenClaw](https://github.com/openclaw/openclaw), tested with 2026.9.36
  (`extended-stable`), and its Node.js requirement
- Docker (Docker Desktop on Windows / macOS)
- An account with an LLM provider supported by OpenClaw, with a model that supports tool
  calling
- About 10 GB of disk space for the images

### 2. Install OpenClaw and connect a model provider

```bash
openclaw onboard
```

Onboarding creates the config, the gateway and the provider login. Pick any supported
provider and either sign-in method: OAuth / subscription, or an API key. With an API key,
onboarding asks for it, tests it and stores it in OpenClaw's state directory. Nothing else
is needed: the harness reads no keys, and this repository has no `.env` file. No agent
container can read the stored key.

**Do not use a CLI-backed runtime** (for example `claude-cli/*` model refs). It runs the
provider's own CLI on the host with its own tools, which bypasses the sandbox even though
the config still reports `sandboxed`.

Check the result:

```bash
openclaw models status
```

### 3. Copy the files

```bash
cp -r skills/thesis               <OPENCLAW_DIR>/skills/
cp    workspace/*.md              <OPENCLAW_DIR>/workspace/
cp -r workspace-archivist         <OPENCLAW_DIR>/
cp -r workspace-leakage-reviewer  <OPENCLAW_DIR>/
mkdir -p <OPENCLAW_DIR>/io <OPENCLAW_DIR>/runs-archive <OPENCLAW_DIR>/leakage-review
```

After onboarding, remove `BOOTSTRAP.md`, `MEMORY.md` and `memory/` from
`<OPENCLAW_DIR>/workspace/` if they exist.

### 4. Build the Docker images

Base image (from the
[OpenClaw sandbox docs](https://github.com/openclaw/openclaw/blob/main/docs/gateway/sandboxing/images-and-setup.md);
bash syntax, so use Git Bash or WSL on Windows):

```bash
docker build -t openclaw-sandbox:bookworm-slim - <<'DOCKERFILE'
FROM debian:bookworm-slim
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
  bash ca-certificates curl git jq python3 ripgrep \
  && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --shell /bin/bash sandbox
USER sandbox
WORKDIR /home/sandbox
CMD ["sleep", "infinity"]
DOCKERFILE
```

Harness images:

```bash
cd docker-image
docker build -t staty-sandbox:latest .                          # archivist, reviewer
docker build -f Dockerfile.full -t staty-sandbox-full:latest .  # Staty
```

### 5. Find Staty's sandbox folder

OpenClaw derives the sandbox folder's name from the agent and its workspace path. Set the
workspace first, then read the folder from `sandbox explain`:

```bash
openclaw config set agents.entries.main.workspace "<OPENCLAW_DIR>/workspace"
openclaw sandbox explain --agent main   # the host path mounted at /workspace
```

That path is `<STATY_SANDBOX_DIR>`. Use exactly the same workspace path in the next step,
or the folder name will differ.

### 6. Apply the configuration

The configuration ships as a patch. It is merged into your existing config and leaves
the gateway, auth and credentials untouched.

```bash
cp openclaw.patch.json5 openclaw.patch.local.json5   # gitignored
```

In `openclaw.patch.local.json5`, replace the placeholders with absolute paths. On
Windows, escape backslashes: `C:\\Users\\you\\.openclaw`.

| Placeholder | Value |
|---|---|
| `<OPENCLAW_DIR>` | OpenClaw state directory |
| `<STATY_SANDBOX_DIR>` | Path from step 5 |

Then apply it:

```bash
openclaw config patch --file openclaw.patch.local.json5 --dry-run
openclaw config patch --file openclaw.patch.local.json5
openclaw config validate
```

The dry run validates the whole patch without writing. A rejected patch writes nothing.

The patch sets these values. Keep them unchanged to keep runs isolated:

| Setting | Value | Why |
|---|---|---|
| `agents.defaults.sandbox.mode` | `all` | every tool runs in Docker |
| `agents.defaults.sandbox.workspaceAccess` | `ro` | agents cannot modify data, skills or tools |
| `agents.defaults.sandbox.docker.network` | `none` | no network |
| `agents.defaults.sandbox.docker.binds` | `[]` | no shared mounts; the reviewer never sees `/io` |
| `agents.defaults.sandbox.sessionToolsVisibility` | `spawned` | no access to earlier conversations |
| `memory.search.*` | `false` | no memory between runs |
| `skills.workshop.autonomous.mode` | `off` | no self-learning |
| `tools.codeMode`, `tools.toolSearch` | `false` | direct tool calls; Code Mode would run JavaScript on the host |
| `agents.defaults.heartbeat.every` | `0m` | no unattended turns |

### 7. Verify

```bash
openclaw sandbox explain --agent main               # /workspace ro, /agent ro, /io
openclaw sandbox explain --agent archivist          # /io, /archive, /review
openclaw sandbox explain --agent leakage-reviewer   # /data ro, /review; no /io
openclaw models status --agent leakage-reviewer
```

### 8. Prepare the sandbox folder

```bash
mkdir -p <STATY_SANDBOX_DIR>/tools
cp tools/run_notebook.py <STATY_SANDBOX_DIR>/tools/
cp your_data.csv <STATY_SANDBOX_DIR>/
```

OpenClaw adds the startup files and skills at the first session and keeps existing files.
It does not refresh the startup files later: after changing `<OPENCLAW_DIR>/workspace/*.md`,
copy them into the sandbox folder too.

## Usage

Start Docker, then:

```bash
openclaw dashboard
```

Chat with the `main` agent:

```
Can you analyse your_data.csv? I want to predict units_sold.
```

Staty asks for confirmation on the decisions that belong to the user: outcome, metric,
rows to drop, doubtful columns. Run output goes to `<OPENCLAW_DIR>/io/<run-id>/`:

| File | Content |
|---|---|
| `report.md` | Human-readable report |
| `scope_contract.json`, `design.json`, `model_plan.json` | Agent decisions |
| `splits.json` | Fold indices |
| `cv_scores.json` | Cross-validation scores |
| `check_log.jsonl` | Every check, including refusals |
| `*.ipynb`, `diagnostics/` | Notebooks and diagnostic plots |

Closed runs are moved to `<OPENCLAW_DIR>/runs-archive/`, together with the reviewer's
report from `<OPENCLAW_DIR>/leakage-review/<run-id>/`.

## TabPFN (optional)

`staty-sandbox-full` includes the TabPFN package, so Staty can use TabPFN-3.5-Fast as a
candidate model. The weights are not included, because they are under a separate
non-commercial licence.

1. Download `tabpfn-v3.5-fast-20260909.safetensors` from
   [Prior-Labs/tabpfn_3_5](https://huggingface.co/Prior-Labs/tabpfn_3_5) into a folder
   `<TABPFN_DIR>`. Keep the file name.
2. In `openclaw.patch.local.json5`, uncomment the `<TABPFN_DIR>:/opt/tabpfn:ro` bind under
   `main` and fill in the path.
3. Apply the patch again (step 6). `sandbox explain --agent main` should now list
   `/opt/tabpfn` (ro).

Without the checkpoint, every other model works. TabPFN fails to load, and the failure is
recorded in the scores.

## License

See [LICENSE](LICENSE). The TabPFN weights are covered by their own licence.
