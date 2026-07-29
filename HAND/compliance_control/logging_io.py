from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from .models import ControlRecord


class CsvControlLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        self.writer: csv.DictWriter | None = None

    def write(self, record: ControlRecord, extra: dict[str, object] | None = None) -> None:
        row = record.to_dict()
        if extra:
            row.update(extra)
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> "CsvControlLogger":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class CsvRowLogger:
    """Flush every generic CSV row so partial hardware logs survive interruption."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        self.writer: csv.DictWriter | None = None

    def write(self, row: dict[str, object]) -> None:
        if self.writer is None:
            self.writer = csv.DictWriter(self.stream, fieldnames=list(row))
            self.writer.writeheader()
        self.writer.writerow(row)
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path: str | Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        raise ValueError("cannot write an empty CSV")
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
