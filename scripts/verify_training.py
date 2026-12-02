import argparse
import json
import math
from pathlib import Path

from src.data.splits import sha256_file
from src.data.tasks import read_jsonl


BETAS = ("0.05", "0.1", "0.3")


def verify(directory: Path, preferences: Path) -> dict:
    from PIL import Image

    expected = sha256_file(preferences)
    reference = None
    manifest = {}
    for beta in BETAS:
        run_dir = directory / f"beta-{beta}"
        configuration = json.loads((run_dir / "run.json").read_text())
        if (configuration.pop("beta") != float(beta) or configuration["preferences_sha256"] != expected
                or not configuration["bf16"] or not configuration["gradient_checkpointing"]):
            raise ValueError(f"Invalid DPO configuration for beta {beta}.")
        if reference is None:
            reference = configuration
        elif configuration != reference:
            raise ValueError(f"Ablation settings beyond beta changed for beta {beta}.")

        gate = json.loads((run_dir / "training.gate.json").read_text())
        adapter = run_dir / "adapter" / "adapter_model.safetensors"
        loss_path = run_dir / "training_log.jsonl"
        logs = [row for row in read_jsonl(loss_path) if "loss" in row]
        loss_steps = [row["step"] for row in logs]
        if (gate["beta"] != float(beta) or not gate["passed"]
                or gate["adapter_sha256"] != sha256_file(adapter) or gate["log_sha256"] != sha256_file(loss_path)
                or loss_steps != list(range(1, gate["optimizer_steps"] + 1))
                or not all(math.isfinite(row["loss"]) and math.isfinite(row["rewards/margins"]) for row in logs)):
            raise ValueError(f"Incomplete or changed DPO artifacts for beta {beta}.")
        if not (run_dir / "adapter" / "adapter_config.json").is_file():
            raise ValueError(f"Missing PEFT config for beta {beta}.")
        curve = run_dir / "training_curve.png"
        with Image.open(curve) as image:
            image.verify()
        manifest[beta] = {**gate, "adapter": str(adapter), "training_curve": str(curve), "training_log": str(loss_path)}
    if len({run["adapter_sha256"] for run in manifest.values()}) != len(BETAS):
        raise ValueError("Expected independently updated adapter weights for each beta.")
    return {"passed": True, "shared_config": reference, "betas": manifest}


def main():
    parser = argparse.ArgumentParser(description="Verify matching independent training runs and complete artifacts.")
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--preferences", required=True, type=Path)
    args = parser.parse_args()
    summary = verify(args.directory, args.preferences)
    manifest = args.directory / "ablation_manifest.json"
    manifest.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Stage 3 passed for beta {', '.join(summary['betas'])}. {manifest}", flush=True)


if __name__ == "__main__":
    main()
