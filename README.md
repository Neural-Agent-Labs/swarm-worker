# SWARM Worker

Puts an NVIDIA GPU to work. The worker connects to a hub, tells it which models
this machine can run, takes one job at a time and sends the result back. It
makes video, images and music, and answers chat requests from a local
[Ollama](https://ollama.com).

There are two kinds of hub:

- **[SWARM Lite](https://github.com/Neural-Agent-Labs/swarm-lite)**: a hub you
  run yourself, for your own machines and people you trust. One process, no
  account anywhere.
- **The shared [SWARM](https://nal.digital/swarm) network**: run by NAL, needs
  a NAL account. It is at an early stage: expect few jobs, and nothing is paid
  out to worker owners today.

One worker can serve both.

## What you need

- Windows 10 or 11, or Linux (x86-64), with an NVIDIA card and a recent driver.
  macOS, AMD and Intel GPUs are not supported.
- 16 GB of video memory for the smallest video builds, 13 GB for the smallest
  image model. See [Models](#models).
- Python 3.11 and git, both on `PATH`.
- About 8 GB of disk for PyTorch and the engine's packages, and room for the
  models you choose. Keep another 20 GB free: with less, the worker takes no
  image, video or music jobs.

No GPU to spare, or only text models? See [Text models only](#text-models-only).

## Quick start with your own hub

**1. Start a hub and make a key.** On any machine with Docker, from a clone of
[swarm-lite](https://github.com/Neural-Agent-Labs/swarm-lite):

```bash
docker compose up -d
docker compose exec hub node src/cli.ts add "my gpu"
```

The second command prints a key that starts with `nfp_`. It is shown once.

**2. Install the worker** on the GPU machine:

```bash
git clone https://github.com/Neural-Agent-Labs/swarm-worker
cd swarm-worker
python launcher.py install
```

This downloads the [WanGP](https://github.com/deepbeepmeep/WanGP) engine at the
version this worker was tested with, then runs WanGP's own setup, which installs
PyTorch. The setup asks two questions; press Enter to accept the defaults.

**3. Download a model.** The worker offers only the image and video models whose
files are on disk, so a new machine offers none. Open the
[control panel](#control-panel) with `nal-worker.bat` on Windows or
`bash nal-worker.sh` on Linux and pick one. Add `--console` where there is no
browser. Close it with Ctrl+C when the download is done.

**4. Join the hub.** Linux:

```bash
export SWARM_HUB_URL=http://your-hub:8787
export SWARM_HUB_KEY=nfp_...
python launcher.py start-earn
```

Windows PowerShell:

```powershell
$env:SWARM_HUB_URL = "http://your-hub:8787"
$env:SWARM_HUB_KEY = "nfp_..."
python launcher.py start-earn
```

`start-earn` starts the engine and takes jobs until you press Ctrl+C. The name
is historical: a SWARM Lite hub pays nothing and charges nothing. If you set the
two variables before opening the panel, its **Start working** button does the
same.

## Joining the shared SWARM network

Open the control panel (`nal-worker.bat` or `bash nal-worker.sh`), sign in with
a NAL account and press **Start working**. To do it without a browser on the
machine, use `python launcher_ui.py`.

## Text models only

This mode needs no engine and no PyTorch, only Python and an Ollama that already
has a model:

```bash
pip install -e .
export NAL_WORKER_LIGHT=1
export SWARM_HUB_URL=http://your-hub:8787 SWARM_HUB_KEY=nfp_...
python launcher.py start-earn
```

## Models

A model is offered to the hub only if the card has enough memory for it.
Downloads are large; the panel shows the size before you start one.

| What | Name in a job | Video memory |
|---|---|---|
| Video | `ltx2.5-int4`, `wan-animate2` | 16 GB |
| Video, RTX 50 series only | `ltx2.5-nvfp4` | 16 GB |
| Video | `t2v`, `i2v`, `ltx2.5`, `ltx2.5-quality`, `minimax-h3` | 24 GB |
| Images | `z-image-turbo`, `z-image-base`, `z-image-control` | 13 GB |
| Images | `hidream` | 14 GB |
| Images | `flux-schnell`, `flux-dev-kontext` | 20 GB |
| Image editing | `qwen-image-edit-2509-int4` | more than 24 GB |
| Image editing | `qwen-image-edit`, `qwen-image-edit-2511` | more than 32 GB |
| Text | whatever your Ollama has | depends on the model |

**Known problem.** LTX-2.5 video gave unusable frames in our last test on the
pinned engine version, and the cause is not settled. Details are in
[the engine report](docs/REVENDOR_2026-12-09-v21.01.md). Try a short clip before
you rely on it.

Optional extras: [text embeddings on the CPU](docs/EMBEDDINGS.md) and
[an existing ComfyUI](docs/COMFYUI_RUNTIME.md). Music needs a separate ACE-Step
1.5 installation, which `install` does not set up.

## Commands

| Command | What it does |
|---|---|
| `python launcher.py install` | First-time setup. `--env venv\|uv\|conda`, `--latest-engine` |
| `python launcher.py start-earn` | Starts the engine and takes jobs. `--no-update`, `--host`, `--port` |
| `python launcher.py start` | Starts only the engine's HTTP API, for local use. Same options |
| `python launcher.py join-net` | Takes jobs using an engine that is already running |
| `python launcher.py status` | Shows versions and the environment |
| `python launcher.py update` | Brings the engine to the pinned version; every start does this too. `--force`, `--latest-engine` |
| `python launcher.py rollback` | Goes back to the previous snapshot. Start with `--no-update` afterwards, or the engine returns to the pinned version |

To update the worker itself, run `git pull` and start it again.

The engine version is in [engine-pin.json](engine-pin.json). `--latest-engine`
takes the newest WanGP instead, which we have not tested.

## Control panel

The panel runs at <http://127.0.0.1:8765>, or on any free port if that one is
taken; the terminal prints the address. It is open only to the machine it runs
on. From it you can download models, choose which work to take, start and stop
the worker, and have it start when you log in.

The engine's API listens on `127.0.0.1:8050`. It trusts whoever can reach it, so
do not use `--host 0.0.0.0` unless something in front of it checks who is
calling.

## Configuration

Environment variables win over the saved file, `.worker/config.json`. The ones
you are likely to need:

| Variable | Default | Meaning |
|---|---|---|
| `SWARM_HUB_URL` | `https://free.nal.digital` | Your hub's address. `off` turns this source off |
| `SWARM_HUB_KEY` | empty | The key your hub gave you |
| `NAL_NET_MODELS` | everything that fits | Comma-separated list of the only models to offer |
| `NAL_NET_EXCLUDE_MODELS` | empty | Models never to offer |
| `NAL_NET_MIN_FREE_GB` | `20` | Free disk space needed to take a job |
| `NAL_NET_WORKER_NAME` | made from the machine and card | Set it if two workers share one machine |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama listens |
| `NAL_WORKER_PANEL_PORT` | `8765` | Port the panel prefers |
| `NAL_WORKER_LIGHT` | off | `1` runs text models only, without the engine |

`SWARM_HUB_URL` and `SWARM_HUB_KEY` are the new names of `NAL_NET_FREE_POOL_URL`
and `NAL_NET_FREE_POOL_KEY`. The old names still work and win if both are set.
Many settings keep `NAL_NET_` from the network's earlier name, so that existing
installations go on working.

Every variable is described in
[worker-config.example.json](worker-config.example.json).

## Tests

No GPU, engine or PyTorch is needed:

```bash
pip install -e ".[dev,music]"
ruff check .
pytest tests -q
```

See [CONTRIBUTING.md](CONTRIBUTING.md) before sending a change.

## Licences

- **This repository** is under the [Apache License 2.0](LICENSE). [NOTICE](NOTICE)
  says exactly what that covers.
- **The WanGP engine is not in this repository.** `install` downloads it from its
  author under the
  [WanGP Community License 2.0](https://github.com/deepbeepmeep/WanGP/blob/main/LICENSE.txt).
  You may use it free of charge, at home and at work. You may not sell it, build
  it into a paid product, or offer paid access to it (as an API or a hosted
  service) without a written licence from its author. That includes charging
  people for jobs this worker runs on it.
- **Models** have their own licences, and some forbid commercial use. Read the
  licence of each model you download.
- **SWARM Lite** has its own licence, for non-commercial use.

More in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
