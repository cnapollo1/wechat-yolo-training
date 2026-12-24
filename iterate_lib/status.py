"""status 子命令：汇总当前迭代状态。"""

from __future__ import annotations

from pathlib import Path

from . import config, dataset, manifest, select

ROOT = config.ROOT


def status_report(root: Path = ROOT) -> dict:
    root = Path(root)
    cfg = config.load_config(root)

    rounds = []
    eval_history = []
    rounds_dir = root / "rounds"
    if rounds_dir.exists():
        for d in sorted(rounds_dir.glob("round-*")):
            try:
                n = int(d.name.split("-", 1)[1])
            except ValueError:
                continue
            m = manifest.load_manifest(root, n)
            if not m:
                continue
            ev = (m.get("train") or {}).get("eval") or {}
            rounds.append({"round": n, "state": m.get("state"), "mAP50": ev.get("mAP50")})
            if ev.get("mAP50") is not None:
                eval_history.append({"round": n, "mAP50": ev.get("mAP50")})

    current_round = rounds[-1]["round"] if rounds else 0
    state = rounds[-1]["state"] if rounds else None

    st = select.load_state(root)
    pool = {
        "raw": len(dataset.list_images(root / cfg["pool_raw"])),
        "processed": len(st.get("processed", [])),
        "rejected": len(st.get("rejected", [])),
    }

    train_imgs = dataset.list_images(root / cfg["train_images"])
    val_imgs = dataset.list_images(root / cfg["val_images"])
    names = config.load_class_names(root / cfg["dataset_yaml"])
    class_boxes: dict[str, int] = {}
    labels_dir = root / cfg["train_labels"]
    if labels_dir.exists():
        for f in labels_dir.glob("*.txt"):
            try:
                text = f.read_text(encoding="utf-8")
            except OSError:
                continue
            for line in text.splitlines():
                parts = line.split()
                if len(parts) != 5:
                    continue
                try:
                    cid = int(parts[0])
                except ValueError:
                    continue
                nm = names.get(cid, str(cid))
                class_boxes[nm] = class_boxes.get(nm, 0) + 1

    if state == "selected":
        next_steps = [f"prelabel --round {current_round}"]
    elif state == "prelabeled":
        next_steps = [f"merge --round {current_round}"]
    elif state == "merged":
        next_steps = [f"train --round {current_round}"]
    elif state == "trained":
        next_steps = ["select (下一轮)"]
    else:
        next_steps = ["select"]

    return {
        "current_round": current_round,
        "state": state,
        "rounds": rounds,
        "next": next_steps,
        "pool": pool,
        "dataset": {"train": len(train_imgs), "val": len(val_imgs), "class_boxes": class_boxes},
        "eval_history": eval_history,
    }
