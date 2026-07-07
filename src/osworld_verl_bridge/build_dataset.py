from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def build_rows(meta_path: Path, examples_dir: Path) -> list[dict]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = []
    index = 0
    for domain, example_ids in meta.items():
        for example_id in example_ids:
            task_path = examples_dir / domain / f"{example_id}.json"
            task = json.loads(task_path.read_text(encoding="utf-8"))
            rows.append(
                {
                    "data_source": "osworld",
                    "prompt": [{"role": "user", "content": task["instruction"]}],
                    "ability": "desktop",
                    "reward_model": {"style": "rule", "ground_truth": ""},
                    "agent_name": "osworld_qwen3vl",
                    "extra_info": {
                        "index": index,
                        "domain": domain,
                        "example_id": example_id,
                        "task_config_path": str(task_path.resolve()),
                    },
                }
            )
            index += 1
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verl parquet data from OSWorld metadata.")
    parser.add_argument("--meta", default="src/evaluation_examples/test_nogdrive.json")
    parser.add_argument("--examples-dir", default="src/evaluation_examples/examples")
    parser.add_argument("--output", default="data/osworld_train.parquet")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = build_rows(Path(args.meta), Path(args.examples_dir))
    pd.DataFrame(rows).to_parquet(output, index=False)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()

