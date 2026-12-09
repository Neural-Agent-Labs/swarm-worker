# Third-party notices

The NAL Worker package is mostly other people's code. This file says whose,
under what terms, and — for the one license that constrains what we may do
with the product — what is settled and what is not.

## The engine: WanGP / Wan2GP

`Wan2GP/` is a vendored copy of the WanGP engine, under the **WanGP Community
License 2.0** (`Wan2GP/LICENSE.txt`, shipped as `LICENSES/WANGP-COMMUNITY-2.0.txt`).

It is not an OSI license, and the distinction matters here rather than being a
formality:

| Permitted | Requires a separate written reseller/commercial license |
|---|---|
| Free use, including inside a company | Selling WanGP itself |
| Modifying it for your own use | White-labelling it |
| Creating outputs, and selling or licensing those outputs | Embedding it in a paid product |
| | Paid API / SaaS / hosted / OEM access to it |

Two consequences for this repository:

**Credit.** The license asks for credit to WanGP when an output created with
it is directly sold or licensed. The panel carries that credit, and so does
`LICENSES/INDEX.txt` in the package.

**Open question — not resolved by this file.** A worker that earns on the NAL
NET network is being paid for access to inference the engine performs. That
reads as "paid hosted access", which the license places behind a written
reseller license we do not have. The no-account local and group modes are not
in question — nobody is paying for anything there. What is in question is the
hub mode with billing attached, and it is a decision for NAL to make with the
licensor, not something code can fix.

Recorded here rather than in a comment because it is the kind of thing that
gets discovered late and expensively.

## Redistribution of bundled open-source code

The WanGP license names a sufficient compliance path for bundles: preserve
in-tree notices, and include standard license texts in a `LICENSES` or similar
directory. The package does both — the engine tree is copied with its notices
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

## Other vendored trees in this repository

Not all of these reach the package; they are listed because they are in the
checkout.

| Tree | License |
|---|---|
| `thirdparty/ACE-Step-1.5/` | MIT |
| `Wan2GP/SageAttention/` | Apache 2.0 |
| `Wan2GP/postprocessing/flashvsr/sparse_sage/` | Apache 2.0 |
| `Wan2GP/postprocessing/mmaudio/ext/bigvgan*/` | MIT (NVIDIA), plus the texts under `incl_licenses/` |
| `Wan2GP/models/wan/ovi/modules/mmaudio/ext/bigvgan*/` | as above |

## Models and weights

No model weights are in this repository or in the package; they are downloaded
on first run. **They carry their own licenses**, which are neither the engine's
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
