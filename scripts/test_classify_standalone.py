#!/usr/bin/env python3
"""Standalone test: verify image classification logic without starting the full service.

Tests the Florence-2 and Molmo2 inference_image() methods directly
(in stub mode if models aren't loaded, or real mode if they are).
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standalone vision classification test")
    parser.add_argument("--models", default="florence2,molmo2-4b", help="Comma-separated model IDs")
    parser.add_argument("--max-images", type=int, default=3, help="Max images to test")
    parser.add_argument("--image-dir", default=r"B:\Developer\UE\NALWorlds\NALWorlds\Saved\VisionTagger\Debug")
    parser.add_argument("--stub", action="store_true", help="Run in stub mode (no real models)")
    args = parser.parse_args()

    from app.vision.manager import VisionModelManager

    img_dir = Path(args.image_dir)
    if not img_dir.exists():
        print(f"Image dir not found: {img_dir}")
        return

    images = sorted(img_dir.glob("*.png"))
    if not images:
        print("No PNG images found")
        return

    # Taxonomy tags from UWTaxonomyTags.h
    taxonomy_tags = [
        "Tree", "Bush", "Flower", "Grass", "Boulder", "Cliff", "Pebble",
        "Pond", "River", "Ground", "Hill",
        "Wall", "Floor", "Ceiling", "Pillar", "Stairs", "Door", "Window",
        "Fence", "Bridge", "Arch", "Roof",
        "Chair", "Table", "Bed", "Shelf", "Cabinet", "Chest", "Bench",
        "Container", "Barrel", "Crate", "Pot", "Weapon", "Tool",
        "Food", "Book", "Candle", "Lantern", "Sign",
        "Lever", "Button", "Wheel", "Gear", "Pipe", "Valve",
        "Lamp", "Torch", "Chandelier", "Fireplace", "Campfire",
        "Cart", "Boat", "Wagon",
        "VendingMachine", "Machine", "Appliance", "Electronics",
        "Bottle", "Glass", "Cup", "Plate",
    ]
    taxonomy_materials = ["Wood", "Stone", "Metal", "Glass", "Fabric", "Crystal", "Bone", "Ice", "Plastic"]
    taxonomy_functions = [
        "Destructible", "Interactable", "Container", "Climbable", "Sittable",
        "LightSource", "Physics", "Hazard", "Pickup", "Blocking", "Decoration",
        "Switch", "Door", "Platform", "Dispensing",
    ]

    models_str = args.models

    print(f"{'='*70}")
    print("  Vision Classification Standalone Test")
    print(f"  Models: {models_str}")
    print(f"  Stub mode: {args.stub}")
    print(f"  Images: {len(images)} from {img_dir}")
    print(f"{'='*70}")

    mgr = VisionModelManager(
        device="cuda:1",
        models_to_load=models_str,
        stub_mode=args.stub,
    )

    print("\nLoading models...")
    start = time.time()
    await mgr.load_models()
    load_time = time.time() - start
    print(f"Models loaded in {load_time:.1f}s")

    for m in mgr.list_models():
        status = "LOADED" if m["loaded"] else "not loaded"
        weights = "real" if m["has_weights"] else "stub"
        print(f"  {m['model_id']}: {status} ({weights})")

    test_images = images[:args.max_images]

    for img_path in test_images:
        print(f"\n{'='*70}")
        print(f"  IMAGE: {img_path.name}")
        print(f"{'='*70}")

        from PIL import Image as PILImage
        pil_image = PILImage.open(str(img_path)).convert("RGB")
        print(f"  Size: {pil_image.size[0]}x{pil_image.size[1]}")

        # Benchmark all models
        results = await mgr.benchmark_image(
            image=pil_image,
            taxonomy_tags=taxonomy_tags,
            taxonomy_materials=taxonomy_materials,
            taxonomy_functions=taxonomy_functions,
            query="This is a 3D game asset mesh screenshot.",
        )

        for r in results:
            model = r.get("model_id", "?")
            cats = r.get("matched_categories", [])
            mats = r.get("matched_materials", [])
            funcs = r.get("matched_functions", [])
            conf = r.get("confidence", 0.0)
            caption = r.get("caption", "")[:150]
            t = r.get("processing_time", 0.0)

            print(f"\n  [{model}] ({t:.2f}s, conf={conf:.2f})")
            print(f"    Categories: {', '.join(cats) if cats else '(none)'}")
            print(f"    Materials:  {', '.join(mats) if mats else '(none)'}")
            print(f"    Functions:  {', '.join(funcs) if funcs else '(none)'}")
            print(f"    Caption:    {caption}")

            raw = r.get("raw_output", "")
            if raw and raw != caption:
                print(f"    Raw:        {raw[:200]}")

            dets = r.get("detections", [])
            if dets:
                print(f"    Detections: {len(dets)}")
                for d in dets[:5]:
                    print(f"      - {d.get('label', '?')}")

    # Cleanup
    await mgr.unload_all()
    print(f"\n{'='*70}")
    print("  Done!")
    print(f"{'='*70}")


if __name__ == "__main__":
    asyncio.run(main())
