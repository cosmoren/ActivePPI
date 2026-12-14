"""Score model calls against manually annotated RGB frames, without starting the simulator."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activeppi.models.gb10 import GB10
from activeppi.models.grounding import locate


def iou(a, b):
    x, y, w, h = a
    left, top, width, height = b
    overlap = max(0, min(x + w, left + width) - max(x, left)) * max(0, min(y + h, top + height) - max(y, top))
    return overlap / (w * h + width * height - overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/gb10.toml")
    parser.add_argument("--output", type=Path, help="new file for per-case predictions and scores")
    args = parser.parse_args()
    client = GB10(args.config)
    fixtures = Path(__file__).with_name("grounding")
    passed = 0
    cases = json.loads((fixtures / "cases.json").read_text())
    result = {"host": client.host, "model": client.model, "configured_revision": client.revision,
              "cases": [], "total": len(cases), "passed": 0}
    if args.output:
        with args.output.open("x") as stream:
            json.dump(result, stream)
    for case in cases:
        row = {"target": case["target"], "image": case["image"], "expected": case["status"]}
        try:
            prediction = locate(client, (fixtures / case["image"]).read_bytes(), case["target"])
            match = prediction["status"] == case["status"]
            if case["status"] == "visible":
                row["iou"] = iou(prediction["bbox_xywh"], case["bbox_xywh"]) if match else 0.
                match = match and row["iou"] >= .5
            row.update(prediction=prediction, passed=match)
        except (ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            row.update(error=str(exc), passed=False)
        passed += int(row["passed"])
        result["passed"] = passed
        result["cases"].append(row)
        if args.output:
            partial = args.output.with_name(args.output.name + ".tmp")
            partial.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
            partial.replace(args.output)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"{passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
