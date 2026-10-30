"""Train the single-class helmet detector with Ultralytics YOLO.

    python scripts/train_detector.py [--name helmet_y11s_960] [--epochs 60] [--batch 16]
    python scripts/train_detector.py --name helmet_y11s_960 --resume --note "why"

Trains on the train split only; Ultralytics uses the val split (held-out games) to pick
best.pt. The test split (other held-out games) is never touched here.
On CUDA OOM the batch is halved and training restarts from scratch, and that is logged.
Writes runs/detect/<name>/provenance.json with dataset hashes, git state and environment.

--resume continues an interrupted run from its weights/last.pt (same epochs, batch, data and
optimizer state; Ultralytics' own resume) and appends the restart to provenance.json under
"resumes". Example: a laptop suspend lost the CUDA context mid-epoch and the trainer hung.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Must be set before CUDA initialises. Without it, Ultralytics' in-process OOM recovery
# (16 -> 8) left fragmented memory and a second "CUDA backend memory error" at 8 -> 4,
# although batch 8 fits in a fresh process.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from fv.provenance import environment, git_state, sha256_file, sha256_labels  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def require_gpu() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available; refusing to train on CPU.")
    cap = torch.cuda.get_device_capability(0)
    if f"sm_{cap[0]}{cap[1]}" not in torch.cuda.get_arch_list():
        raise SystemExit(
            f"torch {torch.__version__} has no kernels for sm_{cap[0]}{cap[1]} "
            f"({torch.cuda.get_device_name(0)}); install a cu128+ build."
        )
    # Run a real kernel: arch-list checks pass on some builds that still fail at launch.
    x = torch.randn(64, 64, device="cuda")
    torch.cuda.synchronize()
    del x
    print(f"GPU: {torch.cuda.get_device_name(0)} sm_{cap[0]}{cap[1]}, torch {torch.__version__}")


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def resume(run_dir: Path, args, YOLO) -> None:
    last = run_dir / "weights/last.pt"
    prov_path = run_dir / "provenance.json"
    if not last.exists() or not prov_path.exists():
        raise SystemExit(f"nothing to resume: need {last} and {prov_path}")
    prov = json.loads(prov_path.read_text())
    ckpt = torch.load(last, map_location="cpu", weights_only=False)
    entry = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "from_checkpoint": str(last),
        "last_completed_epoch": int(ckpt["epoch"]) + 1,  # stored 0-based
        "checkpoint_sha256": sha256_file(last),
        "git": git_state(ROOT),
        "env": environment(),
        "note": args.note,
    }
    del ckpt
    prov.setdefault("resumes", []).append(entry)
    prov_path.write_text(json.dumps(prov, indent=2))
    print(f"resuming {run_dir.name} after epoch {entry['last_completed_epoch']}")
    model = YOLO(str(last))
    model.train(resume=True)
    used = model.trainer.batch_size
    entry["batch_used"] = used
    entry["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    prov["finished"] = entry["finished"]
    prov_path.write_text(json.dumps(prov, indent=2))
    print(f"run: {run_dir}\nbatch used: {used}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data/yolo/dataset.yaml")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--name", default="helmet_y11s_960")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-batch", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="train on a subset (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--note", default="", help="free text stored in provenance.json")
    ap.add_argument("--resume", action="store_true", help="continue <name> from last.pt")
    args = ap.parse_args()

    require_gpu()
    from ultralytics import YOLO

    project = ROOT / "runs/detect"
    run_dir = project / args.name
    if args.resume:
        resume(run_dir, args, YOLO)
        return
    if run_dir.exists():
        raise SystemExit(f"{run_dir} exists; pick a new --name so runs stay traceable")

    data_dir = args.data.parent
    prov = {
        "argv": sys.argv,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "dataset_yaml": str(args.data.resolve()),
        "dataset_yaml_sha256": sha256_file(args.data),
        "labels_sha256": sha256_labels(data_dir / "labels"),
        "data_report_sha256": (
            sha256_file(data_dir / "report.json") if (data_dir / "report.json").exists() else None
        ),
        "git": git_state(ROOT),
        "env": environment(),
        "batch_attempts": [],
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if prov["git"].get("dirty"):
        print(f"WARNING: working tree is dirty; recorded in provenance: {prov['git']}")

    run_dir.mkdir(parents=True)
    prov_path = run_dir / "provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2))

    batch = args.batch
    while True:
        prov["batch_attempts"].append(batch)
        model = YOLO(args.model)
        try:
            model.train(
                data=str(args.data),
                imgsz=args.imgsz,
                batch=batch,
                epochs=args.epochs,
                patience=args.patience,
                cache=False,
                workers=args.workers,
                device=0,
                project=str(project),
                name=args.name,
                exist_ok=True,
                seed=args.seed,
                deterministic=False,
                fraction=args.fraction,
                single_cls=True,
                plots=True,
            )
            break
        except (RuntimeError, torch.OutOfMemoryError) as e:
            if not is_oom(e) or batch // 2 < args.min_batch:
                raise
            print(f"\n*** CUDA OOM at batch={batch}; halving to {batch // 2} and restarting ***\n")
            del model
            torch.cuda.empty_cache()
            batch //= 2
            prov_path.write_text(json.dumps(prov, indent=2))

    # Ultralytics >= 8.4 also halves the batch itself on OOM during epoch 1 (keeping the run
    # going), and args.yaml still shows the requested batch. Record the one actually used.
    used = model.trainer.batch_size
    if used != batch:
        print(f"\n*** Ultralytics reduced batch {batch} -> {used} after CUDA OOM in epoch 1 ***")
        prov["batch_attempts"].append(used)
    batch = used
    prov["batch_used"] = batch
    prov["args_yaml_batch_is_stale"] = used != args.batch
    prov["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    prov_path.write_text(json.dumps(prov, indent=2))
    print(f"run: {run_dir}\nbatch used: {batch} (attempts {prov['batch_attempts']})")


if __name__ == "__main__":
    main()
