"""Command-line prediction.

Usage:
    python predict.py path/to/leaf.jpg [more images...] [--top-k 3] [--json]
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect plant leaf diseases from images.")
    parser.add_argument("images", nargs="+", help="Path(s) to leaf image(s)")
    parser.add_argument("--top-k", type=int, default=3, help="Number of predictions to show")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    args = parser.parse_args()

    from plant_disease.model import LeafDiseaseDetector
    detector = LeafDiseaseDetector()

    output, exit_code = [], 0
    for path in args.images:
        if not Path(path).is_file():
            print(f"[error] File not found: {path}", file=sys.stderr)
            exit_code = 1
            continue
        try:
            preds = detector.predict(path, top_k=args.top_k)
        except Exception as exc:  # noqa: BLE001
            print(f"[error] Could not process {path}: {exc}", file=sys.stderr)
            exit_code = 1
            continue

        if args.json:
            output.append({"image": path, "predictions": [
                {"label": p.label, "plant": p.info.plant, "disease": p.info.disease,
                 "healthy": p.info.is_healthy, "confidence": round(p.confidence, 4)} for p in preds]})
        else:
            best = preds[0]
            print(f"\n{path}")
            print(f"  Result: {best.info.plant} - {best.info.disease} ({best.confidence * 100:.1f}%)")
            for p in preds[1:]:
                print(f"    also possible: {p.info.plant} - {p.info.disease} ({p.confidence * 100:.1f}%)")
            if not best.info.is_healthy and best.info.treatment:
                print("  Treatment: " + "; ".join(best.info.treatment))

    if args.json:
        print(json.dumps(output, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
