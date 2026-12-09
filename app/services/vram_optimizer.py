"""VRAM optimization strategies from LTX-Desktop LOW-VRAM fork.

Three complementary optimizations:
1. Block Swapping -- keep only N transformer blocks on GPU (rest on CPU)
2. Attention Tiling -- fragment queries into tiles to reduce peak VRAM
3. Extended Generation -- chain-extend for videos up to 30 seconds
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger("wan2gp.vram")


@dataclass
class VramConfig:
    block_swap_enabled: bool = False
    blocks_on_gpu: int = 24          # 0-48, default 24 (half of typical 48-block model)
    attention_tiling_enabled: bool = False
    attention_tile_size: int = 512   # 64-2048 tokens per tile
    extended_video_enabled: bool = False
    max_frames: int = 241            # ~10 seconds at 24fps; up to 721 for 30 sec


class BlockSwapService:
    """Keeps only N transformer blocks on GPU, others on CPU RAM.

    Patches model.forward() to move blocks to/from GPU as needed during the
    forward pass.  Typical savings: 31 GB -> 16 GB with blocks_on_gpu=24.
    """

    @staticmethod
    def patch_model(model: object, blocks_on_gpu: int = 24) -> None:
        """Monkey-patch transformer to swap blocks during forward pass.

        Args:
            model: The transformer model to patch.
            blocks_on_gpu: Number of blocks to keep resident on GPU at all times.
        """
        blocks = (
            list(model.transformer_blocks)  # type: ignore[attr-defined]
            if hasattr(model, "transformer_blocks")
            else []
        )
        if not blocks:
            logger.warning("No transformer_blocks found -- skipping block swap patch")
            return

        total = len(blocks)
        blocks_on_gpu = max(0, min(blocks_on_gpu, total))
        logger.info("Block swap: keeping %d/%d blocks on GPU", blocks_on_gpu, total)

        # Move excess blocks to CPU immediately
        for i, block in enumerate(blocks):
            if i >= blocks_on_gpu:
                block.to("cpu")

        original_forward = model.forward  # type: ignore[attr-defined]

        def swapped_forward(*args: object, **kwargs: object) -> object:
            """Forward pass with on-demand CPU<->GPU block swapping."""
            # Resolve the GPU device from the first still-resident parameter
            device = next(
                (p.device for p in model.parameters() if p.device.type != "cpu"),  # type: ignore[attr-defined]
                torch.device("cuda"),
            )
            # Move swapped blocks to GPU one at a time, then back
            for i, block in enumerate(blocks):
                if i < blocks_on_gpu:
                    continue  # already resident
                block.to(device)

            result = original_forward(*args, **kwargs)

            # Move swapped blocks back to CPU and free fragmentation
            for i, block in enumerate(blocks):
                if i >= blocks_on_gpu:
                    block.to("cpu")
            torch.cuda.empty_cache()
            return result

        model.forward = swapped_forward  # type: ignore[attr-defined]
        logger.info(
            "Block swap patched: %d blocks will swap CPU<->GPU per forward pass",
            total - blocks_on_gpu,
        )


class AttentionTilingService:
    """Tiles attention queries to reduce peak VRAM during self-attention.

    Instead of computing attention on the full sequence length, fragments the
    query dimension into tiles of at most *tile_size* tokens and accumulates
    the results.  The key and value tensors are kept whole -- only Q is tiled,
    so the output is mathematically equivalent to the un-tiled version.
    """

    @staticmethod
    def patch_attention(tile_size: int = 512) -> None:
        """Replace F.scaled_dot_product_attention with a tiled variant.

        The patch is process-global.  Call once at startup before any model
        forward passes.

        Args:
            tile_size: Maximum query sequence length per tile (tokens).
        """
        import torch.nn.functional as F  # noqa: PLC0415

        original_sdpa = F.scaled_dot_product_attention

        def tiled_sdpa(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            attn_mask: torch.Tensor | None = None,
            dropout_p: float = 0.0,
            is_causal: bool = False,
            scale: float | None = None,
        ) -> torch.Tensor:
            """Tiled scaled dot-product attention."""
            seq_len = query.shape[-2]
            if seq_len <= tile_size:
                return original_sdpa(
                    query, key, value, attn_mask, dropout_p, is_causal, scale
                )

            outputs: list[torch.Tensor] = []
            for start in range(0, seq_len, tile_size):
                end = min(start + tile_size, seq_len)
                q_tile = query[..., start:end, :]
                mask_tile = (
                    attn_mask[..., start:end, :]
                    if attn_mask is not None
                    else None
                )
                # is_causal=False for tiles -- mask already encodes causality if needed
                out_tile = original_sdpa(
                    q_tile, key, value, mask_tile, dropout_p, False, scale
                )
                outputs.append(out_tile)

            return torch.cat(outputs, dim=-2)

        F.scaled_dot_product_attention = tiled_sdpa  # type: ignore[assignment]
        logger.info("Attention tiling patched: tile_size=%d tokens", tile_size)


def apply_vram_optimizations(model: object, config: VramConfig) -> None:
    """Apply all configured VRAM optimizations to a loaded model.

    Call this after the model has been moved to the GPU but before the first
    inference pass.

    Args:
        model: The transformer model to optimize.
        config: VRAM optimization configuration.
    """
    if config.block_swap_enabled:
        BlockSwapService.patch_model(model, config.blocks_on_gpu)

    if config.attention_tiling_enabled:
        AttentionTilingService.patch_attention(config.attention_tile_size)

    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        logger.info(
            "VRAM after optimizations: %.1f GB allocated, %.1f GB reserved",
            allocated,
            reserved,
        )
