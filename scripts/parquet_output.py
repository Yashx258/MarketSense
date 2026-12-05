"""Publish a complete pending batch without replacing a previous export."""
from os import link
from pathlib import Path
from tempfile import TemporaryDirectory


def write_parquet(frame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged = Path(directory) / "batch.parquet"
        frame.to_parquet(staged, index=False)
        link(staged, output)
