# Third-party notices

This repository is our own code. The things it installs, and the ready-made
package built from it, are mostly other people's. This file says whose, and
under what terms.

## The engine: WanGP / Wan2GP

The WanGP engine is not in this repository. `launcher.py install` downloads it
from its author into `Wan2GP/`, under the **WanGP Community License 2.0**
(`Wan2GP/LICENSE.txt` after install, `LICENSES/WANGP-COMMUNITY-2.0.txt` in the
ready-made package).

It is not an OSI license, and the distinction matters here rather than being a
formality:

| Permitted | Requires a separate written reseller/commercial license |
|---|---|
| Free use, including inside a company | Selling WanGP itself |
| Modifying it for your own use | White-labelling it |
| Creating outputs, and selling or licensing those outputs | Embedding it in a paid product |
| | Paid API / SaaS / hosted / OEM access to it |

Two consequences for anyone running this worker:

**Credit.** The license asks for credit to WanGP when an output created with
it is directly sold or licensed. The panel carries that credit, and so does
`LICENSES/INDEX.txt` in the package.

**Paid use.** Charging people for jobs the engine runs reads as paid hosted
access, which needs a written license from the engine's author. Using the worker
for yourself, for your friends, in a local group or on a hub that charges nobody
does not. Text, embedding and ComfyUI jobs do not use the engine at all.

## Redistribution of bundled open-source code

The WanGP license names a sufficient compliance path for bundles: preserve
in-tree notices, and include standard license texts in a `LICENSES` or similar
directory. The ready-made package does both — the engine tree is copied with its notices
intact -- 42 notice files under `Wan2GP/`, and some 600 across the whole
package once per-wheel metadata is counted -- and
`scripts/build-portable.ps1` assembles `LICENSES/` at the package root.

The same clause explicitly does not require an inventory of package-manager
dependencies installed at build time, so this file does not attempt one; those
wheels carry their own metadata in `python/Lib/site-packages/`.

## What ships in `LICENSES/`

| File | Covers |
|---|---|
| `NAL-WORKER.txt` | NAL's own code — see the repository `LICENSE` |
| `WANGP-COMMUNITY-2.0.txt` | The Wan2GP engine |
| `PYTHON.txt` | The embedded CPython 3.11 interpreter (PSF License) |
| `TCL-TK.txt` | Tcl/Tk, shipped inside the interpreter |
| `INDEX.txt` | Generated at build time: what is in the package and where the rest of the notices live |

## Other third-party trees

None of these are in this repository: they appear on a machine after the engine
or ACE-Step is installed.

| Tree | License |
|---|---|
| `thirdparty/ACE-Step-1.5/` | MIT |
| `Wan2GP/SageAttention/` | Apache 2.0 |
| `Wan2GP/postprocessing/flashvsr/sparse_sage/` | Apache 2.0 |
| `Wan2GP/postprocessing/mmaudio/ext/bigvgan*/` | MIT (NVIDIA), plus the texts under `incl_licenses/` |
| `Wan2GP/models/wan/ovi/modules/mmaudio/ext/bigvgan*/` | as above |

## Models and weights

No model weights are in this repository or in the package; they are downloaded
when you choose a model. **They carry their own licenses**, which are neither the engine's
nor ours, and several of them restrict commercial use. Anyone shipping a
worker configured for a particular model needs to read that model's license —
the download step does not check it and cannot.

One is worth naming because it is unusually unencumbered: the embedding model
`microsoft/bitnet-embedding-0.6b` is **MIT**, and so is `bitnet.cpp`, the
llama.cpp fork whose `llama-embedding` binary runs it. Neither is vendored
here. The weights download on demand like every other model; the binary is
built or installed by the operator, and the worker simply declines to advertise
embeddings when it cannot find one. Nothing about that path touches the WanGP
license question above, because the engine is not involved in it at all.
