import json
import argparse
from pathlib import Path


def analyze_data(metrics):
    stages = [int(stage) for stage in metrics.keys()]
    stage_num = max(stages)
    last_stage_metrics = metrics[str(stage_num)]
    last_total_score = last_stage_metrics.get("total_score", 0.0)

    fwts = []
    bwts = []
    avg_ratios = []
    avg_currents = []

    for stage, stage_metrics in metrics.items():
        fwts.append(stage_metrics.get("forward_transfer", 0.0))
        bwts.append(stage_metrics.get("backward_transfer", 0.0))
        avg_ratios.append(min(stage_metrics.get("avg_ratio", 0.0), 1.0))
        avg_currents.append(stage_metrics.get("avg_current", 0.0))

    avg_fwt = sum(fwts) / (len(fwts) - 1) if fwts and len(fwts) > 1 else 0.0
    avg_bwt = sum(bwts) / (len(bwts) - 1) if bwts and len(bwts) > 1 else 0.0
    avg_ratio = sum(avg_ratios) / len(avg_ratios) if avg_ratios else 0.0
    avg_current = sum(avg_currents) / len(avg_currents) if avg_currents else 0.0

    print(f"Analysis Results:")
    print(f"  Last stage total score:     {last_total_score:.4f}")
    print(f"  Average backward transfer: {avg_bwt:.4f}")
    print(f"  Average forward transfer:   {avg_fwt:.4f}")
    print(f"  Average current task score: {avg_current:.4f}")
    print(f"  Average retention ratio:    {avg_ratio:.4f}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Analysis metrics on CPD. Using an .npy file.")
    )
    parser.add_argument("--input", "-i", required=True, type=Path)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    with open(args.input, "r") as f:
        data = json.load(f)

    assert "best_stage_metrics" in data, "Missing 'best_stage_metrics' in JSON data"
    analyze_data(data["best_stage_metrics"])
