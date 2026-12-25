#!/usr/bin/env python3
"""迭代训练工具 CLI：select / prelabel / merge / train / status。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from iterate_lib import (  # noqa: E402
    merge as merge_mod,
    pool_index as pool_index_mod,
    prelabel as prelabel_mod,
    select as select_mod,
    status as status_mod,
    train as train_mod,
)


def _add_json_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", default=argparse.SUPPRESS,
                        help="JSON 输出")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="iterate", description="迭代训练工具")
    _add_json_flag(parser)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("select", help="硬图选择")
    _add_json_flag(p)
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--rare", action="store_true")

    p = sub.add_parser("prelabel", help="预标 + 几何吸附")
    _add_json_flag(p)
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--conf", type=float, default=None)

    p = sub.add_parser("merge", help="合并校验与入库")
    _add_json_flag(p)
    p.add_argument("--round", type=int, default=None)

    p = sub.add_parser("train", help="增量微调 + 回放")
    _add_json_flag(p)
    p.add_argument("--round", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--accept", action="store_true")

    p = sub.add_parser("tag-pool", help="池截图自动预打标（生成 pool/index.json）")
    _add_json_flag(p)
    p.add_argument("--force", action="store_true")
    p.add_argument("--max-images", type=int, default=None)

    p = sub.add_parser("status", help="状态汇总")
    _add_json_flag(p)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "select":
            out = select_mod.select_round(round_no=args.round, batch_size=args.batch, rare=args.rare)
        elif args.cmd == "prelabel":
            out = prelabel_mod.prelabel_round(round_no=args.round, conf=args.conf)
        elif args.cmd == "merge":
            out = merge_mod.merge_round(round_no=args.round)
        elif args.cmd == "train":
            out = train_mod.train_round(round_no=args.round, epochs=args.epochs,
                                        imgsz=args.imgsz, accept=args.accept)
        elif args.cmd == "tag-pool":
            out = pool_index_mod.tag_pool(force=args.force, max_images=args.max_images)
        else:
            out = status_mod.status_report()
    except Exception as exc:  # noqa: BLE001
        print(f"[iterate] error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
