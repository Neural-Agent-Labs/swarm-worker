# NAL Worker — GPU Inference for NAL NET

A GPU inference worker for the NAL NET distributed marketplace. Install on home gaming or workstation GPUs, log in with your NAL account, and earn credits by processing AI jobs (video generation, vision analysis, inpainting, segmentation, enhancement).

## Quick Start

1. **Download and extract** the worker package
2. **Double-click `Launch_HIVE_Worker.bat`** (Windows) or run `./launch-hive-worker.sh` (Linux)
3. A **control panel opens in your browser** — everything happens there
4. **Sign in** with your NAL account, **download the required model**, press **Start earning**

The panel always shows a single next step, so there is nothing to read and no
commands to type. Python, PyTorch and CUDA are bundled — nothing to install first.

> **@todo** The package has no published download location yet. Until one exists,
> a release is produced with `scripts/build-portable.ps1` (Windows) or
> `scripts/build-portable.sh` (Linux) and handed over by hand.
>
> Updates are on and signed in every build from 24.09.2026. The worker reads
> `https://models.nal.digital/agent/manifest.json` and accepts only a manifest
> signed with the release key whose public half is baked into
> `worker_agent/config.py`; the private half is held by whoever signs releases
> (`~/.nal/agent-release-key.pem`) and is never in this repository.
> `scripts/publish-agent-update.py --version X.Y.Z` builds and signs a bundle;
> two `aws s3 cp` commands put it on the bucket, tarball first. Builds made
> before that date carry no key and no channel and can only be reached by
> handing over a new package once.

## Features

- **Browser control panel** — one primary button showing the next step, live GPU/model/job status
- **Bundled runtime** — embedded Python, PyTorch and CUDA; no prerequisites beyond an NVIDIA driver
- **Terminal fallback** — `--console` starts the arrow-key TUI for SSH sessions and headless boxes
- **Starts with the machine** — a logon scheduled task on Windows, a systemd **user** unit on Linux; neither needs root (see [Keeping it running](#keeping-it-running))
- **Auto-update with rollback** — Pull latest engine, automatic version snapshots for safety
- **Model management** — Download from R2 (primary) or HuggingFace (fallback), verify integrity, resume support
- **NAL NET integration** — HTTP polling worker, reputation-based scoring, input-based pricing (not execution time)
- **Live dashboard** — GPU utilization, job queue, earnings, worker status
- **Windows and Linux** — x86-64, NVIDIA only; macOS cannot run this worker (see Requirements)

## Requirements

- **GPU** — NVIDIA GeForce/RTX/Tesla. **16 GB VRAM for video jobs**, which are
  the best-paid class: every video model in the catalog declares a floor of 16 GB
  (`t2v`, `i2v`, `wan-animate2`) or 24 GB (`ltx2.5`, `minimax-h3`). This line
  previously read "8GB+ VRAM (minimum for LTX-2 model)", which was wrong in the
  one direction that costs someone money — an 8 GB card downloads nothing, is
  offered no video job, and earns nothing on the class it was bought for.
  An 8–12 GB card is still useful: image generation, LLM and embedding jobs all
  run there, and the panel now says so instead of reporting a bare "Ready".
- **OS** — Windows 10+ or Linux (Ubuntu 20.04+). **Not macOS**: both build
  scripts install the CUDA 12.8 build of PyTorch, which has no macOS wheels at
  all, and the worker needs an NVIDIA GPU that no Mac has. A Mac cannot build
  the package and could not take a job from one.
- **Driver** — NVIDIA 525+. No CUDA toolkit and **no Python** — both are bundled
- **Disk** — ~6 GB for the package, plus the models you choose. Budget **~15 GB**
  on a 16 GB card and **~25 GB** on a 24 GB card: the one model marked required
  is the best video model your card can run, and that is `t2v` at 11.78 GB or
  `ltx2.5` at 18.15 GB. ("The required one is ~3 GB" was the download size of a
  distilled build that is not what the catalog marks required.)

## Installation

### For a worker (the packaged build)

```
Windows : double-click  Launch_HIVE_Worker.bat
Linux   : ./launch-hive-worker.sh
```

The control panel opens in the browser and drives the rest. On a machine with no
browser — a server, or over SSH — append `--console` for the terminal menu.

### Keeping it running

The panel is the parent of the engine and the agent, so closing the window or
dropping the SSH session takes the worker off the network with it. **Start with
my computer** in the panel fixes that, per user and without root:

| | Mechanism | Starts when |
|---|---|---|
| Windows | Scheduled task with a logon trigger, or the per-user `Run` key when creating a task is refused | you sign in |
| Linux | systemd **user** unit at `~/.config/systemd/user/nal-worker.service` | your session starts |
| macOS | not implemented | — |

Both restart the worker after a crash and are removed by turning the switch off
again — one `schtasks /Delete`, or one deleted unit file.

On Linux there is one caveat the panel states explicitly. A systemd *user* unit
starts when you **log in**, not when the machine **boots**, because the user
manager is torn down at logout. To make a headless box come back on its own
after a reboot, enable lingering once — the one step here that needs privilege,
which is why the worker will not do it for you:

```bash
loginctl enable-linger "$USER"
```

The panel reports which of the two you have rather than claiming the stronger
one. Where there is no systemd user session at all — a container, WSL without
`systemd=true`, a musl/OpenRC distribution — the card is hidden and says why;
run the worker under your own supervisor there. macOS is deliberately not
implemented: it would be a launchd agent, and the packaged build installs
CUDA-only PyTorch, so there would be no jobs for it to keep alive.

### For development (this repository)

Public mirror: [Neural-Agent-Ledger/nal-net-worker](https://github.com/Neural-Agent-Ledger/nal-net-worker).

```bash
git clone https://github.com/Neural-Agent-Ledger/nal-net-worker.git
cd nal-net-worker
poetry install

python launcher_gui.py    # browser control panel
python launcher_ui.py     # terminal menu
```

### Building a release

```powershell
.\scripts\build-portable.ps1 -Version 0.3.0        # Windows
```
```bash
./scripts/build-portable.sh 0.3.0                  # Linux
```

Both embed a standalone Python 3.11 plus PyTorch (cu128) and the engine, so the
output folder runs on a target machine that has only an NVIDIA driver. The build
needs [uv](https://astral.sh/uv) and internet access on the **build** machine only.

That gives you a folder. For something you can hand to someone, add `-Zip` /
`--zip`:

```powershell
.\scripts\build-portable.ps1 -Version 0.4.0 -Zip
```
```bash
./scripts/build-portable.sh 0.4.0 --zip
```

which additionally writes, next to the folder:

| | |
|---|---|
| `dist/nal-worker-<v>.zip` | the archive, unpacking to a single folder |
| `dist/nal-worker-<v>.zip.sha256` | in `sha256sum -c` format |
| `dist/download/index.html` | the download page, built from the archive on disk |

Archiving ~7 GB takes minutes, which is why it is opt-in rather than part of
every build; `-CompressLevel 1` / `--compress-level 1` trades a few percent of
size for roughly a third of the time.

The page is written whether or not a hosting URL is known, and says the link is
not set when it is not. Once the channel is decided, pass `-DownloadUrl` /
`--url` -- or re-run just the page with

```bash
python scripts/package_release.py --source dist/nal-worker-0.4.0 \
    --skip-archive --url https://.../nal-worker-0.4.0.zip
```

which reuses the archive already on disk instead of spending another pass on it.

## Usage

### Interactive Menu (Recommended)

Run the launcher TUI — it handles everything interactively:

```bash
python launcher_ui.py
```

**Main menu options:**

| Option | What it does |
|--------|------------|
| Start & Earn | Launch worker, join NAL NET marketplace, start earning |
| Start Local Only | Run service locally (no marketplace, for testing) |
| Install / Reinstall | Detect GPU, install PyTorch + CUDA + dependencies |
| Update Engine | Fetch latest Wan2GP, install new models (with rollback) |
| Manage Models | Download, verify, or remove AI models |
| NAL NET Account | Login, logout, account status, re-provision worker |
| Status | Show GPU, environment, version info |
| Rollback | Restore previous working version from snapshot |

### Command Line (Advanced)

```bash
# Install (first time, auto-detects GPU)
python launcher.py install

# Start worker (default, auto-updates)
python launcher.py start

# Start with custom options
python launcher.py start --no-update --port 8150

# Update engine and dependencies
python launcher.py update --force

# Restore previous version
python launcher.py rollback

# Show version and status
python launcher.py status
```

## NAL NET Integration

After login, your worker is provisioned with:

- **Workspace labels** — Free tier / public / private workspace membership
- **Reputation score** — Starts at 0.1, improves with successful job completions
- **Pricing class** — Input-based pricing (models 1-10 input units per job)

The worker communicates with Hub entirely via HTTP polling — no Hatchet SDK or R2 credentials required on the worker side.

**Earning model:**
- You earn NAL credits for each completed job
- Pricing is input-based, not execution time (faster GPU = same pay, but more jobs/hour)
- Premium models (larger, slower) = more credits per job
- Reputation score improves with job success rate

**Workspaces:**
- Free workspace — Open marketplace, anyone can submit
- Public workspace — Your jobs visible to other users
- Private workspace — Whitelisted users only

## Model Management

### Available Models

Run `python launcher_ui.py` and select "Manage Models" to see live status:

| Model | Category | Size | Required | Purpose |
|-------|----------|------|----------|---------|
| LTX-2 Distilled (Q4, fast) | Generation | 3.2 GB | Yes | Fastest video generation, good quality at low VRAM |
| Molmo2 4B | Vision | 8.5 GB | No | Quality analysis, artifact detection, face detection |
| VideoMind 2B | Vision | 4.0 GB | No | Temporal consistency, script compliance analysis |
| Stable Diffusion XL Inpainting | Inpaint | 6.5 GB | No | Image inpainting and editing |
| SAM2 (Segment Anything 2) | Segment | 350 MB | No | Image and video segmentation, masking tools |
| RIFE 4.22 | Enhance | 30 MB | No | Increase video FPS via AI frame interpolation |
| Real-ESRGAN 4x | Enhance | 67 MB | No | AI video upscaling 2x-4x resolution |

**Download strategies:**

- **Minimum (3.2 GB)** — Only LTX-2 Distilled (required)
- **Recommended (15+ GB)** — LTX-2 + vision models for quality control
- **All (~24 GB)** — Every model for maximum marketplace availability

### Download Models

```bash
# Interactive (recommended)
python launcher_ui.py
# Select "Manage Models" → choose models to download

# Command line (in launcher.py)
python launcher.py models download-required    # Just LTX-2
python launcher.py models download-all         # All models
python launcher.py models verify               # Check integrity
```

Models are stored in `Wan2GP/.hf_cache/` and downloaded from:
1. **HuggingFace Hub** (primary download source)

Resume is automatic — interrupted downloads pick up where they left off.

Resume is automatic — interrupted downloads pick up where they left off.

## Configuration

### Config File

After first login, configuration is saved to `.worker/config.json`:

```json
{
  "api_key": "sk-...",
  "user_id": 12345,
  "email": "you@example.com",
  "hub_url": "https://api.nal.digital/v1/net",
  "worker_name": "nal-worker-rtx4090",
  "worker_type": "nal_net",
  "pricing_class": "video_gen"
}
```

`.worker/config.json` is the **only** path the agent reads. Keys that are not
fields of `worker_agent.config.WorkerConfig` are dropped silently, so do not
invent them — `worker-config.example.json` is the annotated template.

### Environment Variables

`NAL_NET_*` overrides the config file — env wins. Set none of them and the
saved file is used unchanged; set some and only those change. This is the only
way to configure a **container**: `python -m worker_agent login` opens a
browser, and a container has none.

The full annotated list lives in `worker-config.example.json` under
`_env_overrides`. The ones you normally need:

```bash
# Credentials (or use `python -m worker_agent login` interactively)
export NAL_NET_API_KEY=sk-...
export NAL_NET_USER_ID=12345
export NAL_NET_EMAIL=you@example.com

# Hub connection — defaults to production (https://api.nal.digital/v1/net)
export NAL_NET_HUB_URL=http://localhost:8160

# Worker identity. Leave WORKER_NAME unset and the agent derives
# nal-worker-{user_id}-{gpu-model} — which COLLIDES if you run two workers on
# the same host with the same GPU, so set it explicitly when you do.
export NAL_NET_WORKER_NAME=my-worker
export NAL_NET_PRICING_CLASS=video_gen

# Which models this worker serves. Specialising keeps one checkpoint warm in
# VRAM instead of evicting and reloading it on every job.
export NAL_NET_MODELS=ltx2.5,t2v,i2v
export NAL_NET_VIDEO_MODEL_TYPE=ltx2_25_22B_distilled

# Wan2GP service (local)
export NAL_WAN2GP_WAN2GP_PATH=/path/to/Wan2GP
export NAL_WAN2GP_GPU=cuda:0
export NAL_WAN2GP_PORT=8050
export NAL_WAN2GP_HOST=0.0.0.0
```

### Video models

`GET /api/video/models` lists the curated aliases a client may request, with
each one's VRAM floor and whether it produces a soundtrack. The catalog is
`app/services/video_models.py`; adding a model is one entry there.

Aliases are a **wire contract** — nal-net keys its job queue on the submitted
`model` string, so renaming one strands every job already queued under the old
name. Advertise an alias only once its weights are on disk (see
`worker-models.curated.json`), or the worker will accept the job and then stall
on a multi-GB cold download inside the job timeout.

## Architecture

```
launcher_ui.py (Interactive TUI)
    ↓ spawns
launcher.py (Installer, updater, runner)
    ├── install — PyTorch + CUDA + dependencies
    ├── start   — Run wan2gp service (port 8050)
    └── models  — Download and verify AI models

wan2gp service (FastAPI :8050)
    ├── /api/generate    — Video generation jobs
    ├── /api/vision      — Vision analysis
    ├── /api/inpaint     — Image inpainting
    ├── /api/enhance     — Image enhancement
    ├── /api/segment     — Video segmentation
    └── /health          — Health check

    Calls worker_agent/ when NAL NET enabled:
        ├── agent.py     — HTTP polling loop (GET /api/workers/poll)
        ├── auth.py      — Login to NAL Users, provision with Hub
        ├── config.py    — Persistent configuration (api_key + hub_url)
        ├── runtime_adapter.py — Interface to wan2gp service
        └── dashboard.py — Live status display

    Reports results via Hub HTTP endpoints:
        ├── POST /api/jobs/{id}/progress   — Stream progress updates
        ├── GET  /api/jobs/{id}/upload-url — Get pre-signed upload URL
        └── POST /api/jobs/{id}/complete   — Mark job done with result URL

Models: Wan2GP/.hf_cache/
Config: .worker/config.json
Snapshots: .worker/snapshots/
```

## Development

### Project Structure

```
wan2gp/
├── launcher_ui.py           # Interactive TUI (cross-platform)
├── launcher.py              # CLI installer/updater/runner
├── model_manager.py         # Download, verify, manage models
├── pyproject.toml           # Python package definition
├── .env.example             # Environment variables reference
│
├── app/                     # Wan2GP FastAPI service
│   ├── main.py             # App entry point, lifespan
│   ├── config.py           # Settings (GPU device, paths, etc)
│   ├── api/                # Route handlers
│   ├── services/           # SmartQueue, JobManager, ModelRegistry
│   ├── engine/             # Wan2GP initialization
│   ├── vision/             # Vision models (matting, detection)
│   ├── inpaint/            # Inpainting pipeline
│   ├── enhance/            # Image enhancement
│   └── segment/            # Video segmentation (SAM 2)
│
├── worker_agent/           # NAL NET integration (HTTP polling)
│   ├── agent.py            # HTTP polling loop (polls Hub for jobs)
│   ├── auth.py             # Login and provisioning
│   ├── config.py           # Configuration management (api_key + hub_url)
│   ├── runtime_adapter.py  # Interface to wan2gp service
│   └── dashboard.py        # Live status display
│
├── tests/                  # Unit and integration tests
│
└── Wan2GP/                 # Wan2GP engine (cloned at install)
    ├── wgp.py             # Official Wan2GP Python API
    └── .hf_cache/         # Downloaded model weights
```

### Running Locally

```bash
# Install with dev dependencies
poetry install --with dev

# Run service locally (no NAL NET)
poetry run python launcher.py start --no-update

# Run with custom port
poetry run python launcher.py start --port 8150

# Or directly:
cd app && PYTHONPATH=. python main.py --host 0.0.0.0 --port 8050
```

### Running Tests

```bash
poetry install --with dev
poetry run pytest tests/ -v
```

### Code Style

```bash
# Format code
poetry run ruff format src/

# Lint
poetry run ruff check src/

# Type check
poetry run mypy src/
```

## Troubleshooting

### GPU Not Detected

**Error:** "GPU: Not detected" in status menu

**Fix:**
1. Check `nvidia-smi` runs and shows your GPU
2. Ensure NVIDIA drivers installed (update at nvidia.com)
3. For laptops, check NVIDIA Control Panel — GPU might be off
4. Try: `python launcher.py install --force` to reinstall CUDA

### Login Fails

**Error:** "Invalid credentials" or "Login failed"

**Fix:**
1. Check NAL Users service is running (localhost:8086)
2. Verify email and password are correct
3. Check internet connection (auth needs to reach NAL servers)
4. For offline setup: provide credentials via environment variables (see Configuration)

### Model Download Fails

**Error:** "Download failed" or "Connection timeout"

**Fix:**
1. Check internet connection is stable
2. Verify HuggingFace (hf://) is accessible (fallback source)
3. If R2 is down, downloads automatically retry via HF
4. Resume from interruption: select model again, download continues

### Worker Won't Join Marketplace

**Error:** "Hub registration failed" or "Not provisioned"

**Fix:**
1. Ensure NAL NET Hub (localhost:8160 or configured URL) is reachable
2. Check your API key in `.worker/config.json` is valid
3. Re-provision: Menu → NAL NET Account → Re-provision
4. Offline mode: Start without marketplace using "Start Local Only"

### Service Crashes on Start

**Error:** "Port already in use" or "CUDA out of memory"

**Fix:**
1. Port in use — change port: `python launcher.py start --port 8150`
2. CUDA OOM — close other GPU apps, or download smaller model
3. Check logs: `cat .worker/update.log` for recent errors
4. Rollback to last working version: Menu → Rollback

### High CPU / GPU Not Responsive

**Info:** Worker seems stuck or slow

**Fix:**
1. Check job queue — some jobs timeout after 10 minutes
2. View live dashboard in launcher menu
3. Logs: `tail -f .worker/update.log`
4. Restart: Ctrl+C and start again (current job may be interrupted)

## FAQ

**Q: How much can I earn?**
A: Depends on GPU speed and model pricing. Faster GPU = more jobs/hour. Premium models = higher pay per job. Typical home GPU: $5-20/month at current pricing.

**Q: Can I run multiple workers?**
A: Yes, separate installations on different GPUs/machines. Use different directories and ports.

**Q: What if my internet drops during a job?**
A: Job is cancelled and marked failed. You don't lose credentials — just reconnect when internet is back.

**Q: Can I use AMD/Intel GPUs?**
A: Not yet — only NVIDIA CUDA is supported. ROCm (AMD) support coming in future releases.

**Q: How do I report bugs or request features?**
A: Open an issue on the NAL services GitHub repo (see ecosystem docs).

## License

- **NAL's own code** — [Apache License 2.0](LICENSE); scope in [NOTICE](NOTICE).
- **The engine** — not in this repository. `python launcher.py install` clones
  WanGP into `Wan2GP/` under the
  [WanGP Community License 2.0](https://github.com/deepbeepmeep/WanGP/blob/main/LICENSE.txt):
  free to use, including at work, but selling it, embedding it in a paid product
  or offering paid hosted access to it needs a written licence from its author.
- **Everything else vendored, and the model weights** —
  [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

Run your own free pool with this worker and
[nal-net-selfhost](https://github.com/Neural-Agent-Ledger/nal-net-selfhost).

## See Also

- [CLAUDE.md](CLAUDE.md) — Development setup and project structure
- [../../ECOSYSTEM.md](../../ECOSYSTEM.md) — Full NAL platform overview
- [../../docs/PORT_REGISTRY.md](../../docs/PORT_REGISTRY.md) — Service port allocations
