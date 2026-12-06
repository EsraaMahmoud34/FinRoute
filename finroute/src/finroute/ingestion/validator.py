"""FinRoute v4.2 schema validation helpers."""

from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator

from finroute.core.config import SCHEMA_PATH


class OutputValidator:
    def __init__(self, schema_path: str | Path = SCHEMA_PATH):
        self.schema_path = Path(schema_path)
        with self.schema_path.open(encoding="utf-8") as stream:
            schema = json.load(stream)
        Draft202012Validator.check_schema(schema)
        self._validator = Draft202012Validator(schema)

    def validate(self, output: dict) -> list[str]:
        errors = sorted(
            self._validator.iter_errors(output),
            key=lambda error: tuple(str(part) for part in error.absolute_path),
        )
        return [
            f"{'/'.join(str(part) for part in error.absolute_path) or '/'}: {error.message}"
            for error in errors
        ]


def validate_output(output: dict, schema_path: str | Path = SCHEMA_PATH) -> list[str]:
    return OutputValidator(schema_path).validate(output)

