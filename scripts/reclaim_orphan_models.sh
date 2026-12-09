#!/usr/bin/env bash
#
# DISABLED 2026-08-26. The list this script deletes is wrong, and wrong in the
# direction that costs the most: it names required text encoders as orphans.
#
#   gemma-3-12b-it-qat-q4_0-unquantized  LTX-2's text encoder,  13.2 GB
#   Qwen3                                flux2's and z_image's text encoder
#   umt5-xxl                             wan's text encoder
#   Wan2.1_VAE.safetensors               a VAE, required by every wan model
#
# The reachability pass behind docs/MODEL_AUDIT_2026-07-18.md read each model's
# `URLs`, `preload_URLs` and `VAE_URLs` and concluded that anything no model
# named was unused. But the engine declares its big encoders in a *different*
# property, `text_encoder_URLs`, assigned inside `query_model_def` by 20 of 26
# handlers (e.g. Wan2GP/models/ltx2/ltx2_handler.py:512-522), and none of them
# list encoder weights in `query_model_files` either. So every encoder on the
# disk looked unowned, and 102 GB of "reclaimable" is mostly the set of files
# without which the models do not generate at all.
#
# This is not hypothetical. On the dev box, `Qwen3/` is gone and
# `gemma-3-12b-it-qat-q4_0-unquantized/` holds only its 39 MB of tokenizer JSON
# with the 13.2 GB of weights missing -- which is exactly the state this script
# leaves behind, since the engine re-fetches the tokenizer files (they ARE in
# query_model_files) and nothing re-fetches the weights until a job needs them.
# The bill for that came to 3h04m of downloading inside a job that then failed,
# and a second attempt of 36 min, with nothing on disk at the end of either.
#
# The intent -- reclaim weights nothing can reach -- is legitimate, and the disk
# really is at 99%. What is missing is a list built from what the engine
# actually loads. `engine-model-files.json` is that enumeration; regenerate it
# with `scripts/refresh_engine_files.py`, subtract it (and the shared files)
# from what is on disk, and the remainder is the honest orphan set.
#
# Done once as a check (26.08.2026, report only): of 55.9 GB in `ckpts`, the
# snapshot claims all but **15.9 GB** -- not 102. And that 15.9 GB is not a
# delete list either: the snapshot covers the curated model set, so weights
# owned by a runtime it does not enumerate read as unclaimed too. Everything
# over 100 MB in that remainder turned out to be exactly that -- ACE-Step's
# music transformers, the LGM photo3d weights, the Z-Image ControlNet, and the
# three LTX ic-lora control files that `worker-models.curated.json` already
# lists under `optional_addons`. So the honest reclaimable set here is close to
# nothing, and the original 102 GB was off by more than six times in the
# direction of deleting things the models need.
#
# Until then this script refuses to run. The old list is kept below, renamed,
# so that work does not start from a blank page -- but every entry in it must be
# re-derived before it is believed.

cat >&2 <<'WHY'
reclaim_orphan_models.sh is disabled.

Its orphan list names required text encoders -- gemma-3-12b (LTX-2), Qwen3
(flux2 / z_image), umt5-xxl (wan), Wan2.1_VAE -- because the reachability pass
that produced it never looked at `text_encoder_URLs`. Running it with --delete
removes the weights those models need, and the loss is only discovered by a job
that downloads for hours and then fails.

Rebuild the list from engine-model-files.json (scripts/refresh_engine_files.py)
before reclaiming anything. See the comment at the top of this file.
WHY
exit 1

# --- unverified, retained for the rewrite; NOT a list of things to delete ----
#
# UNVERIFIED_ORPHANS=(
#   "Wan2_2_Fun_VACE_A14B_LOW_quanto_mbf16_int8.safetensors"
#   "Wan2_2_Fun_VACE_A14B_HIGH_quanto_mbf16_int8.safetensors"
#   "hunyuan_video_1.5_i2v_480_quanto_bf16_int8.safetensors"
#   "hunyuan_video_1_5_VAE_fp32.safetensors"
#   "gemma-3-12b-it-qat-q4_0-unquantized"   # REQUIRED: LTX-2 text encoder
#   "Qwen3"                                 # REQUIRED: flux2 / z_image encoder
#   "Qwen3-Embedding-0.6B"
#   "umt5-xxl"                              # REQUIRED: wan text encoder
#   "umt5_base"
#   "Wan2.1_VAE.safetensors"                # REQUIRED: wan VAE
#   "Wan2.1_VAE_upscale2x_imageonly_real_v1.safetensors"
#   "instantdrag" "xlm-roberta-large" "siglip_vision_model"
#   "roformer" "chinese-wav2vec2-base" "wav2vec" "pyannote"
#   "Glyph-SDXL-v2" "det_align" "flow" "scribble"
# )
# LORA_ORPHANS=( "Wan2GP/loras/wan_i2v" "Wan2GP/loras/wan" )
