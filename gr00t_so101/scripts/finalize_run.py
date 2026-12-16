#!/usr/bin/env python3
"""Keep the single final checkpoint and remove only verified duplicate root weights."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if len(sys.argv) not in {2, 3}:
        raise SystemExit("usage: finalize_run.py OUTPUT_DIR [EXPECTED_STEP]")
    output = Path(sys.argv[1]).resolve()
    checkpoints = sorted(path.name for path in output.glob("checkpoint-*"))
    expected = f"checkpoint-{int(sys.argv[2])}" if len(sys.argv) == 3 else None
    if expected is None:
        if len(checkpoints) != 1:
            raise RuntimeError(f"expected exactly one checkpoint: {checkpoints}")
        expected = checkpoints[0]
    if checkpoints != [expected]:
        raise RuntimeError(f"unexpected checkpoints: {checkpoints}, expected={expected}")
    checkpoint = output / expected

    index = checkpoint / "model.safetensors.index.json"
    single = checkpoint / "model.safetensors"
    if not index.is_file() and not single.is_file():
        raise FileNotFoundError("checkpoint model weights are missing")

    removed: list[str] = []
    root_weights = list(output.glob("model*.safetensors"))
    root_index = output / "model.safetensors.index.json"
    if root_index.is_file():
        root_weights.append(root_index)
    for root_file in root_weights:
        checkpoint_file = checkpoint / root_file.name
        if not checkpoint_file.is_file():
            raise FileNotFoundError(
                f"cannot verify root duplicate: {checkpoint_file}"
            )
        if sha256(root_file) != sha256(checkpoint_file):
            raise RuntimeError(f"root and checkpoint weights differ: {root_file.name}")
    for root_file in root_weights:
        root_file.unlink()
        removed.append(root_file.name)

    result = {
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint),
        "checkpoints": checkpoints,
        "removed_verified_root_duplicates": removed,
    }
    (output / "completion.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
