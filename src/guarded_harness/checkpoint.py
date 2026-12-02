"""Atomically publish complete JSON checkpoints."""

import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path


class Checkpoint:
    def __init__(self, path: Path):
        self.path = path

    def load(self) -> dict:
        with self.path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def save(self, data: dict) -> None:
        # 先写入同目录临时文件，再原子替换。中途退出时，旧检查点仍完整可读。
        fd, name = tempfile.mkstemp(prefix=".checkpoint-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(data, stream, ensure_ascii=False, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            with suppress(FileNotFoundError):
                os.unlink(name)
