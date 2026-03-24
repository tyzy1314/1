"""Create a deterministic stratified validation subset."""
import argparse
import json
import random
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build a fixed stratified eval subset")
    parser.add_argument("--source", required=True, help="Source ImageFolder directory")
    parser.add_argument("--output", required=True, help="Output subset directory")
    parser.add_argument("--cap-per-class", type=int, default=10, help="Max images per class")
    parser.add_argument("--seed", type=int, default=20260322, help="Sampling seed")
    return parser.parse_args()


def main():
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)

    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    manifest = {
        "source": str(source),
        "output": str(output),
        "cap_per_class": args.cap_per_class,
        "seed": args.seed,
        "classes": {}
    }

    for class_dir in sorted([p for p in source.iterdir() if p.is_dir()], key=lambda p: p.name):
        images = sorted(
            [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}],
            key=lambda p: p.name
        )
        sample_count = min(args.cap_per_class, len(images))
        selected = images[:]
        rng.shuffle(selected)
        selected = sorted(selected[:sample_count], key=lambda p: p.name)

        target_dir = output / class_dir.name
        target_dir.mkdir(parents=True, exist_ok=True)
        for image_path in selected:
            shutil.copy2(image_path, target_dir / image_path.name)

        manifest["classes"][class_dir.name] = {
            "available": len(images),
            "selected": sample_count,
            "files": [p.name for p in selected]
        }

    manifest_path = output / "subset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved subset to: {output}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
