"""Shared bootstrap for the local scripts: put src/ on the path, build a Storage."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from airaware.storage import Storage  # noqa: E402


def add_storage_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--storage", default=os.environ.get("AIRAWARE_STORAGE_URI", "./data"),
        help="s3://your-bucket (uses your AWS credentials) or a local folder. "
             "Default: $AIRAWARE_STORAGE_URI or ./data")


def get_storage(args) -> Storage:
    return Storage(args.storage)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        sys.exit(f"Set {name} first (OpenAQ key: sign up at https://explore.openaq.org).")
    return value
