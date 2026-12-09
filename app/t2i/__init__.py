"""Text-to-image manager package.

Exposes T2IManager for plain text-to-image (and qwen image-edit) generation
through Wan2GP's WanGPSession. Multiple model aliases (z-image-turbo,
z-image-base, qwen-image-edit, flux-schnell, hidream) are routed to the
appropriate Wan2GP model_type, with single-slot LRU eviction to keep VRAM in
budget on 16GB GPUs.

Phase 6C-light: also exposes the character-reference store on the manager
(register_character_reference / list_characters / build_character_suffix)
for cross-panel character consistency in Comic Studio.
"""

from app.t2i import preprocessors
from app.t2i.manager import T2IManager, T2IModelSpec

__all__ = ["T2IManager", "T2IModelSpec", "preprocessors"]
