"""Publish a complete export without truncating the previous result."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def validate_output(output: Path, suffix: str) -> None:
    if output.suffix and output.suffix.lower() != suffix:
        raise ValueError(f"Expected an output ending in {suffix} or no extension")
    if output.is_symlink() or (output.exists() and not output.is_file()):
        raise ValueError(f"Choose a regular file for the export: {output}")


@contextmanager
def staged_output(output: Path, suffix: str) -> Iterator[Path]:
    output.parent.mkdir(parents=True, exist_ok=True)
    validate_output(output, suffix)
    with TemporaryDirectory(dir=output.parent, prefix=".rewardlab-") as directory:
        completed = Path(directory) / ("result" + suffix)
        yield completed
        if not completed.stat().st_size:
            raise OSError("The export was empty")
        if output.exists():
            completed.chmod(output.stat().st_mode & 0o777)
        completed.replace(output)
