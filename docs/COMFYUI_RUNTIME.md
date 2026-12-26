# Running jobs on a ComfyUI you already have

The worker can attach to a ComfyUI running on your machine and run jobs on it,
alongside — or instead of — the bundled Wan2GP engine.

It is **attached, never installed**. We do not download ComfyUI, start it, stop
it, or put models in it. It is your server with your models and your
extensions; the worker connects to it and sends jobs.

## Turning it on

Start ComfyUI however you normally do. That is the whole setup — the worker
looks for one on `http://127.0.0.1:8188` at startup and registers a `comfyui`
runtime if it finds one.

Somewhere else, or on another port:

```
NAL_COMFYUI_URL=http://192.168.1.50:8188
```

The check is not "is something listening on 8188". It asks `/system_stats` and
requires a ComfyUI-shaped answer, so an unrelated service on that port will not
be mistaken for one — a worker that advertises what it cannot run loses
reputation on every job it then fails.

## Workflows are the capabilities

ComfyUI has no "run model X" API. A job is a node graph, so what the worker can
offer is whatever graphs it has been given.

One ships: `comfy-sd-t2i`, the stock Stable Diffusion txt2img graph, which
needs `v1-5-pruned-emaonly.safetensors`.

To add your own:

1. Build it in ComfyUI until it runs the way you want.
2. **Save (API format)** — not the normal save. The API format is the graph;
   the normal one is the canvas.
3. Drop the file in `comfyui-workflows/` next to the worker (or set
   `NAL_COMFYUI_WORKFLOWS`).
4. Add an `nal` block at the top so the worker knows what it is:

```json
{
  "nal": {
    "capability": "comfy-flux-t2i",
    "requires": ["flux1-dev.safetensors"],
    "inputs": {
      "prompt": "6.text",
      "seed":   "3.seed",
      "width":  "5.width",
      "height": "5.height"
    }
  },
  "prompt": { ...the exported graph... }
}
```

- `capability` is what the hub routes on. Reusing a bundled name replaces it.
- `requires` lists checkpoint filenames exactly as ComfyUI shows them. The
  worker asks your install what it has and **will not advertise a workflow
  whose checkpoint is missing**.
- `inputs` maps a job parameter to `"<node id>.<input name>"`, both of which
  are already in the exported file. A parameter the graph does not use is
  simply ignored, so a workflow with no negative prompt needs no placeholder.

If you leave the `nal` block out entirely, the file still loads: the capability
becomes the filename, nothing is required, and no parameters are substituted —
useful for a fixed graph you just want run.

## What it does not do yet

It has not been run against a live ComfyUI. The HTTP contract is covered by
tests against the shapes its API documents (`tests/test_comfyui_runtime.py`),
which says our side is right and says nothing about theirs. Treat the first
real job as the actual test, and please report what happens.

Progress is polled through `/history` and `/queue` rather than read from the
websocket, so progress within a job is coarse — pending, running, done. A job
you cancel is removed from the queue, and `/interrupt` is only sent when your
job is the one actually executing, so cancelling never kills something else
you or the worker is running on the same ComfyUI.
