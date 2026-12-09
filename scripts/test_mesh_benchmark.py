#!/usr/bin/env python3
"""Benchmark test: classify mesh screenshots with all vision models.

Usage:
    python scripts/test_mesh_benchmark.py [--url http://localhost:8150] [--image-dir PATH]

Sends each mesh image to the /api/vision/benchmark endpoint and prints
a comparison table of model results (categories, materials, functions,
confidence, timing).
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import httpx

# Full taxonomy from UWTaxonomyTags.h
TAXONOMY_CATEGORIES = [
    # Natural.Vegetation
    "Tree", "Bush", "Flower", "Grass",
    # Natural.Rock
    "Boulder", "Cliff", "Pebble",
    # Natural.Water
    "Pond", "River",
    # Natural.Terrain
    "Ground", "Hill",
    # Structure
    "Wall", "Floor", "Ceiling", "Pillar", "Stairs", "Door", "Window",
    "Fence", "Bridge", "Arch", "Roof",
    # Furniture
    "Chair", "Table", "Bed", "Shelf", "Cabinet", "Chest", "Bench",
    # Prop
    "Container", "Barrel", "Crate", "Pot", "Weapon", "Tool",
    "Food", "Book", "Candle", "Lantern", "Sign",
    # Mechanical
    "Lever", "Button", "Wheel", "Gear", "Pipe", "Valve",
    # Lighting
    "Lamp", "Torch", "Chandelier", "Fireplace", "Campfire",
    # Vehicle
    "Cart", "Boat", "Wagon",
    # Additional common types
    "VendingMachine", "Machine", "Appliance", "Electronics",
    "Bottle", "Glass", "Cup", "Plate", "Knife", "Fork", "Spoon",
    "Oven", "Toaster", "CoffeeMachine", "Barrel",
]

TAXONOMY_MATERIALS = [
    "Wood", "Stone", "Metal", "Glass", "Fabric", "Crystal", "Bone", "Ice",
    "Plastic", "Rubber", "Ceramic",
]

TAXONOMY_FUNCTIONS = [
    "Destructible", "Interactable", "Container", "Climbable", "Sittable",
    "LightSource", "Physics", "Hazard", "Pickup", "Blocking", "Decoration",
    "Switch", "Door", "Platform", "Dispensing", "Electrical",
]


def encode_image(path: Path) -> str:
    """Read and base64-encode an image file."""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def run_benchmark(
    url: str,
    image_path: Path,
    model_ids: list[str] | None = None,
) -> dict:
    """Send an image to the benchmark endpoint and return results."""
    payload = {
        "image": encode_image(image_path),
        "taxonomy_tags": TAXONOMY_CATEGORIES,
        "taxonomy_materials": TAXONOMY_MATERIALS,
        "taxonomy_functions": TAXONOMY_FUNCTIONS,
        "query": "This is a 3D game asset mesh rendered from a specific angle.",
    }
    if model_ids:
        payload["model_ids"] = model_ids

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{url}/api/vision/benchmark", json=payload)
        resp.raise_for_status()
        return resp.json()


def run_single_classify(
    url: str,
    image_path: Path,
    model_id: str,
) -> dict:
    """Send an image to the classify endpoint."""
    payload = {
        "image": encode_image(image_path),
        "model_id": model_id,
        "taxonomy_tags": TAXONOMY_CATEGORIES,
        "taxonomy_materials": TAXONOMY_MATERIALS,
        "taxonomy_functions": TAXONOMY_FUNCTIONS,
        "query": "This is a 3D game asset mesh rendered from a specific angle.",
    }

    with httpx.Client(timeout=120.0) as client:
        resp = client.post(f"{url}/api/vision/classify", json=payload)
        resp.raise_for_status()
        return resp.json()


def print_results(image_name: str, data: dict) -> None:
    """Print benchmark results as a comparison table."""
    print(f"\n{'='*80}")
    print(f"  IMAGE: {image_name}")
    print(f"  Total time: {data.get('total_processing_time', 0):.2f}s")
    print(f"  Image: {data.get('image_width', '?')}x{data.get('image_height', '?')}")
    print(f"{'='*80}")

    for r in data.get("results", []):
        model = r.get("model_id", "?")
        cats = r.get("matched_categories", [])
        mats = r.get("matched_materials", [])
        funcs = r.get("matched_functions", [])
        conf = r.get("confidence", 0.0)
        caption = r.get("caption", "")[:120]
        t = r.get("processing_time", 0.0)

        print(f"\n  [{model}] ({t:.2f}s, confidence={conf:.2f})")
        print(f"    Categories: {', '.join(cats) if cats else '(none)'}")
        print(f"    Materials:  {', '.join(mats) if mats else '(none)'}")
        print(f"    Functions:  {', '.join(funcs) if funcs else '(none)'}")
        print(f"    Caption:    {caption}")

        dets = r.get("detections", [])
        if dets:
            print(f"    Detections: {len(dets)} objects")
            for d in dets[:5]:
                print(f"      - {d.get('label', '?')} at {d.get('bbox', '?')}")

    print()


def check_service(url: str) -> bool:
    """Check if the wan2gp service is running."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{url}/health")
            return resp.status_code == 200
    except Exception:
        return False


def list_models(url: str) -> list[dict]:
    """List available vision models."""
    with httpx.Client(timeout=10.0) as client:
        resp = client.get(f"{url}/api/vision/models")
        resp.raise_for_status()
        return resp.json().get("models", [])


def main():
    parser = argparse.ArgumentParser(description="Benchmark mesh classification models")
    parser.add_argument(
        "--url", default="http://localhost:8150",
        help="wan2gp service URL (default: http://localhost:8150)",
    )
    parser.add_argument(
        "--image-dir",
        default=r"B:\Developer\UE\NALWorlds\NALWorlds\Saved\VisionTagger\Debug",
        help="Directory with mesh screenshot PNGs",
    )
    parser.add_argument(
        "--models", nargs="*", default=None,
        help="Model IDs to test (default: all loaded)",
    )
    parser.add_argument(
        "--single", action="store_true",
        help="Use /classify endpoint per-model instead of /benchmark",
    )
    parser.add_argument(
        "--max-images", type=int, default=0,
        help="Max images to test (0 = all)",
    )
    args = parser.parse_args()

    # Check service
    if not check_service(args.url):
        print(f"ERROR: wan2gp not reachable at {args.url}")
        print("Start the service first: python -m app.main")
        sys.exit(1)

    # List available models
    models = list_models(args.url)
    print("\nAvailable vision models:")
    for m in models:
        status = "LOADED" if m.get("loaded") else "not loaded"
        weights = "with weights" if m.get("has_weights") else "stub"
        print(f"  - {m['model_id']}: {status} ({weights}) on {m.get('device', '?')}")

    # Find images
    img_dir = Path(args.image_dir)
    if not img_dir.exists():
        print(f"ERROR: Image directory not found: {img_dir}")
        sys.exit(1)

    images = sorted(img_dir.glob("*.png"))
    if not images:
        images = sorted(img_dir.glob("*.jpg"))
    if not images:
        print(f"ERROR: No images found in {img_dir}")
        sys.exit(1)

    if args.max_images > 0:
        images = images[:args.max_images]

    print(f"\nTesting {len(images)} images from: {img_dir}")
    print(f"Taxonomy: {len(TAXONOMY_CATEGORIES)} categories, "
          f"{len(TAXONOMY_MATERIALS)} materials, {len(TAXONOMY_FUNCTIONS)} functions")

    # Run benchmarks
    all_results = {}
    total_start = time.time()

    for img_path in images:
        print(f"\n>>> Processing: {img_path.name} ...")

        if args.single:
            # Test each model individually via /classify
            model_ids = args.models or [m["model_id"] for m in models if m.get("loaded")]
            combined = {"results": [], "total_processing_time": 0, "image_width": 0, "image_height": 0}
            for mid in model_ids:
                data = run_single_classify(args.url, img_path, mid)
                for r in data.get("results", []):
                    combined["results"].append(r)
                combined["total_processing_time"] += data.get("total_processing_time", 0)
            print_results(img_path.name, combined)
            all_results[img_path.name] = combined
        else:
            # Use /benchmark endpoint
            data = run_benchmark(args.url, img_path, args.models)
            print_results(img_path.name, data)
            all_results[img_path.name] = data

    total_elapsed = round(time.time() - total_start, 2)

    # Summary
    print(f"\n{'='*80}")
    print("  BENCHMARK SUMMARY")
    print(f"  Images tested: {len(images)}")
    print(f"  Total elapsed: {total_elapsed}s")
    print(f"{'='*80}")

    # Per-model aggregate
    model_stats: dict[str, dict] = {}
    for _img_name, data in all_results.items():
        for r in data.get("results", []):
            mid = r.get("model_id", "?")
            if mid not in model_stats:
                model_stats[mid] = {
                    "total_time": 0, "total_confidence": 0,
                    "images": 0, "matched_any": 0,
                }
            model_stats[mid]["total_time"] += r.get("processing_time", 0)
            model_stats[mid]["total_confidence"] += r.get("confidence", 0)
            model_stats[mid]["images"] += 1
            if r.get("matched_categories"):
                model_stats[mid]["matched_any"] += 1

    for mid, stats in model_stats.items():
        n = stats["images"]
        avg_time = stats["total_time"] / n if n else 0
        avg_conf = stats["total_confidence"] / n if n else 0
        match_rate = stats["matched_any"] / n * 100 if n else 0
        print(f"\n  [{mid}]")
        print(f"    Avg time:       {avg_time:.2f}s")
        print(f"    Avg confidence: {avg_conf:.2f}")
        print(f"    Match rate:     {match_rate:.0f}% ({stats['matched_any']}/{n})")

    # Save detailed results
    out_path = img_dir / "benchmark_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Detailed results saved to: {out_path}")


if __name__ == "__main__":
    main()
