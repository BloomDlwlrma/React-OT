"""Generate the 4 arm config JSONs under ``configs/bh_pilot_4arm/`` from
``reactot.trainer.bh_config_defaults`` (single source of defaults).

Run from the repo root::

    python -m reactot.trainer.write_bh_arm_configs --output-directory configs/bh_pilot_4arm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from reactot.trainer.bh_config_defaults import ARM_SPECS, default_arm_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", default="configs/bh_pilot_4arm")
    parser.add_argument("--winning-graph", default="knn", choices=["knn", "radius"],
                        help="Graph resolution for arms whose graph is the Arm-0-vs-Arm-1 winner.")
    args = parser.parse_args()
    out = Path(args.output_directory)
    out.mkdir(parents=True, exist_ok=True)
    for arm in ARM_SPECS:
        cfg = default_arm_config(arm, graph_resolution=args.winning_graph)
        (out / f"{arm}.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("wrote", out / f"{arm}.json")


if __name__ == "__main__":
    main()
