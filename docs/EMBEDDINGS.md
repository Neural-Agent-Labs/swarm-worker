# Text embeddings on the worker

The worker can embed text chunks on the **CPU** using
[`microsoft/bitnet-embedding-0.6b`](https://huggingface.co/microsoft/bitnet-embedding-0.6b)
— 1.58-bit ternary weights, 408 MiB on disk, 1024 dimensions, a 32k context,
MIT licence.

It is off unless you turn it on, and this page is how.

## Why it is worth turning on

Everything else the worker does needs the GPU, so it all queues behind
everything else. Embedding does not: it uses no VRAM and runs while a video is
generating. On a machine that is already earning, it is close to free capacity.

`NAL_BITNET_THREADS` exists because "close to free" is a claim that has to stay
true. The default is **half the cores**, on the reasoning that taking the whole
machine would trade a paying job's throughput for embeddings nobody asked to
prioritise. Raise it on a machine that is not generating.

Quality is not the compromise you would expect from a 1.58-bit model: 67.60 on
MMTEB eng v2 against 67.95 for its own FP16 teacher, at 2.28× the CPU
throughput. It was trained at that precision rather than quantised down to it.

## Getting the binary

The ternary `i2_s` kernels are not in mainline llama.cpp, so the binary has to
come from [bitnet.cpp](https://github.com/microsoft/BitNet), Microsoft's fork.
It is a C++ build and it needs **clang** — gcc and MSVC will not do.

```bash
git clone --recursive https://github.com/microsoft/BitNet.git
cd BitNet
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DGGML_NATIVE=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON
cmake --build build --target llama-embedding -j
```

`-DGGML_NATIVE=ON` tunes the build to the CPU it is compiled on, which is what
you want when building for your own machine. For a binary that has to run on
someone else's, replace it with:

```
-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON
-DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF
```

The worker finds it in this order: `NAL_BITNET_BIN`, then `bin/llama-embedding`
beside the package, then `PATH`. If you set `NAL_BITNET_BIN` it is used or
nothing is — no falling back to a different build on `PATH`, because debugging
the wrong binary is worse than a clear failure.

## Getting the weights

They are group `bitnet_embed` in `engine-model-files.json`, so the normal model
download path handles them, or fetch by hand:

```bash
hf download microsoft/bitnet-embedding-0.6b \
  bitnet-embeddings-0.6b-bf16-i2_s.gguf \
  --local-dir Wan2GP/ckpts/bitnet
```

Override the location with `NAL_BITNET_MODEL`.

## Checking it took

The runtime advertises `bitnet-embed-0.6b` only when it can find **both** the
binary and the weights. Half-installed is reported honestly — `installed: true,
enabled: false` — rather than advertised, because a worker that claims a
capability it cannot serve wins jobs, fails them, and loses reputation for it.

```bash
python -c "from runtimes.registry import discover_runtimes; \
  print(discover_runtimes().get('bitnet_embed'))"
```

## Sending it work

```json
{"model": "bitnet-embed-0.6b", "params": {"input": ["first chunk", "second chunk"]}}
```

`input` takes a string or a list, and `texts` works as a synonym. The result
comes back as JSON in `result_text`:

```json
{"model": "bitnet-embed-0.6b", "dimensions": 1024, "role": "passage",
 "embeddings": [[0.0239, 0.6826, ...], [...]]}
```

### `role` — the one thing you can get wrong quietly

This is an E5-family model, which means the text being searched **for** and the
text being searched **through** are marked with different prefixes, and the two
only occupy the same space when both are marked correctly.

Get it wrong and nothing complains. You still get a 1024-dimension unit vector.
It just retrieves worse, and there is nothing anywhere to attribute that to.

| `role` | Use for | Prefix |
|---|---|---|
| `passage` *(default)* | Documents you are indexing | `passage: ` |
| `query` | A search string | `query: ` |
| `none` | You are prefixing them yourself | — |

The role used is echoed back in the result, because by retrieval time nobody
remembers how a stored vector was made, and comparing across roles is exactly
the mistake this is here to prevent. Text already carrying the prefix is not
prefixed twice.

### Two failure modes that fail loudly, on purpose

An empty or whitespace-only chunk **fails the job**, naming its index. A count
mismatch between chunks and returned vectors also fails the job. Both could
have been papered over — skip the blank, return what came back — and both would
then shift every vector after the gap onto the wrong text, which a vector index
has no way to show you.

## Billing

There is no `embedding` operation in the nal-net catalog yet, exactly as there
is none for `llm`. On the paid hub these jobs would pay the worker and charge
the customer nothing. Local and P2P group modes are unaffected — nothing is
billed there by design. Adding it needs a nal-users catalog migration.
