"""Train a continuous-time encoder and optionally export time-stamped node vectors."""

import argparse
import json
from pathlib import Path

from .events import read_events, sample
from .experiment import experiment


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, help="CSV of source,target,time,value")
    cli.add_argument("--epochs", type=int, default=2)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, help="Write node embeddings to a new JSON file")
    cli.add_argument(
        "--snapshot",
        choices=["train", "end"],
        default="train",
        help="Export memory at the end of training history or after all observations",
    )
    args = cli.parse_args()
    rows = read_events(args.input) if args.input else sample()
    result, embeddings = experiment(rows, args.epochs, args.seed, args.snapshot)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        payload = json.dumps(
            {"time": result["embedding_time"], "embeddings": embeddings.tolist()}, allow_nan=False
        )
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))
