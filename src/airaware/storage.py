"""One tiny storage interface with two backends: S3 (production) and a local folder
(tests and local runs). The pipeline code never talks to boto3 directly."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd


class NotFound(KeyError):
    pass


class Storage:
    def __init__(self, uri: str):
        self.uri = uri.rstrip("/")
        if self.uri.startswith("s3://"):
            import boto3

            rest = self.uri[5:]
            self.bucket, _, prefix = rest.partition("/")
            self.prefix = prefix.strip("/")
            self._s3 = boto3.client("s3")
            self.root = None
        else:
            path = self.uri[7:] if self.uri.startswith("file://") else self.uri
            self.root = Path(path)
            self.root.mkdir(parents=True, exist_ok=True)
            self.bucket = None
            self.prefix = ""

    # -- helpers -------------------------------------------------------------
    @property
    def is_s3(self) -> bool:
        return self.bucket is not None

    def _k(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def s3_uri(self, key: str) -> str:
        if not self.is_s3:
            raise RuntimeError("s3_uri() needs an S3-backed Storage")
        return f"s3://{self.bucket}/{self._k(key)}"

    def key_from_uri(self, uri: str) -> str:
        head = f"s3://{self.bucket}/"
        if not uri.startswith(head):
            raise ValueError(f"{uri} is not in bucket {self.bucket}")
        key = uri[len(head):]
        if self.prefix:
            if not key.startswith(self.prefix + "/"):
                raise ValueError(f"{uri} is outside prefix {self.prefix}")
            key = key[len(self.prefix) + 1:]
        return key

    # -- bytes ---------------------------------------------------------------
    def put_bytes(self, key: str, data: bytes) -> None:
        if self.is_s3:
            self._s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)
        else:
            path = self.root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)

    def get_bytes(self, key: str) -> bytes:
        if self.is_s3:
            from botocore.exceptions import ClientError

            try:
                return self._s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()
            except ClientError as exc:
                if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                    raise NotFound(key) from exc
                raise
        path = self.root / key
        if not path.is_file():
            raise NotFound(key)
        return path.read_bytes()

    def exists(self, key: str) -> bool:
        try:
            self.get_bytes(key)
            return True
        except NotFound:
            return False

    def list_keys(self, prefix: str = "") -> list[str]:
        if self.is_s3:
            keys, token = [], None
            while True:
                kw = {"Bucket": self.bucket, "Prefix": self._k(prefix)}
                if token:
                    kw["ContinuationToken"] = token
                resp = self._s3.list_objects_v2(**kw)
                for obj in resp.get("Contents", []):
                    k = obj["Key"]
                    keys.append(k[len(self.prefix) + 1:] if self.prefix else k)
                if not resp.get("IsTruncated"):
                    break
                token = resp["NextContinuationToken"]
            return sorted(keys)
        out = []
        for p in self.root.rglob("*"):
            if p.is_file():
                rel = p.relative_to(self.root).as_posix()
                if rel.startswith(prefix):
                    out.append(rel)
        return sorted(out)

    # -- json / parquet ------------------------------------------------------
    def put_json(self, key: str, obj) -> None:
        self.put_bytes(key, json.dumps(obj, indent=2, default=str).encode())

    def get_json(self, key: str):
        return json.loads(self.get_bytes(key))

    def put_parquet(self, key: str, df: pd.DataFrame) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.put_bytes(key, buf.getvalue())

    def get_parquet(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(io.BytesIO(self.get_bytes(key)))
