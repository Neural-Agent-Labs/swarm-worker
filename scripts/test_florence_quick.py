#!/usr/bin/env python3
"""Quick Florence-2 classification test on mesh images."""
import asyncio
import glob
import os
import sys
import time

sys.path.insert(0, str(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from app.vision.models.florence import FlorenceModel

TAGS = [
    "Chair", "Table", "VendingMachine", "Machine", "Appliance", "Electronics",
    "Cabinet", "Barrel", "Container", "Shelf", "Door", "Window", "Sign",
    "Lamp", "Lever", "Button", "Gear", "Pipe", "Oven", "Toaster",
]
MATS = ["Metal", "Plastic", "Glass", "Wood", "Stone"]
FUNCS = ["Interactable", "Container", "Dispensing", "Decoration", "Blocking", "Switch"]

IMAGE_DIR = r"B:\Developer\UE\NALWorlds\NALWorlds\Saved\VisionTagger\Debug"


async def main():
    m = FlorenceModel(device="cuda:1")
    await m.load()
    print(f"Florence-2 loaded: model={'REAL' if m._model else 'STUB'}")

    images = sorted(glob.glob(os.path.join(IMAGE_DIR, "*.png")))
    print(f"Found {len(images)} images\n")

    for img_path in images:
        name = os.path.basename(img_path)
        img = Image.open(img_path).convert("RGB")

        t0 = time.time()
        result = await m.inference_image(
            img,
            taxonomy_tags=TAGS,
            taxonomy_materials=MATS,
            taxonomy_functions=FUNCS,
        )
        elapsed = time.time() - t0

        print(f"--- {name} ({elapsed:.2f}s) ---")
        print(f"  Caption: {result['caption'][:150]}")
        print(f"  Categories: {result['matched_categories']}")
        print(f"  Materials:  {result['matched_materials']}")
        print(f"  Functions:  {result['matched_functions']}")
        print(f"  Confidence: {result['confidence']:.2f}")
        dets = result.get("detections", [])
        if dets:
            for d in dets[:5]:
                print(f"  Detection: {d['label']}")
        print()

    await m.unload()


if __name__ == "__main__":
    asyncio.run(main())
