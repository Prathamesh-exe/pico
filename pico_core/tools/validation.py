"""Model-argument validation and safe coercion against tool parameter schemas."""

from __future__ import annotations

import copy
import re
from typing import Any, Mapping

from ..errors import ToolError
from .base import Tool

_TYPE_LABELS: dict[str, str] = {
    "string": "a string",
    "integer": "an integer",
    "number": "a number",
    "boolean": "a boolean",
    "object": "an object",
    "array": "an array",
    "null": "null",
}
_INT_RE = re.compile(r"^[+-]?\d+$")
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_BOOL_TRUE = {"true", "1", "yes", "on"}
_BOOL_FALSE = {"false", "0", "no", "off"}


class ToolValidationError(ToolError):
    """Model-facing argument validation failure."""


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _display_path(path: str) -> str:
    return f" `{path}`" if path else ""


def _coerce_scalar(value: Any, type_name: str, path: str) -> Any:
    if type_name == "string":
        if isinstance(value, str):
            return value
    elif type_name == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str) and _INT_RE.fullmatch(value.strip()):
            return int(value.strip())
    elif type_name == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        if isinstance(value, str) and _NUMBER_RE.fullmatch(value.strip()):
            return float(value.strip())
    elif type_name == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in _BOOL_TRUE:
                return True
            if lowered in _BOOL_FALSE:
                return False
    elif type_name == "null":
        if value is None:
            return None
    elif type_name == "object":
        if isinstance(value, Mapping):
            return dict(value)
    elif type_name == "array":
        if isinstance(value, (list, tuple)):
            return list(value)
    expected = _TYPE_LABELS.get(type_name, type_name)
    got = _json_type(value)
    raise ToolValidationError(
        f"Invalid argument{_display_path(path)}: must be {expected}, got {got}."
    )


def _validate_value(
    value: Any,
    schema: Any,
    path: str,
    *,
    required: bool = True,
    coerce: bool = True,
) -> Any:
    if not isinstance(schema, Mapping):
        return copy.deepcopy(value)
    declared = schema.get("type")
    if isinstance(declared, str):
        types = [declared]
    elif isinstance(declared, (list, tuple)):
        types = [str(item) for item in declared if isinstance(item, str)]
    else:
        types = []

    if value is None:
        if "null" in types or (not required and not types):
            return None
        if not required:
            return None
        expected = (
            " or ".join(_TYPE_LABELS.get(item, item) for item in types)
            if types
            else "a value"
        )
        raise ToolValidationError(
            f"Invalid argument{_display_path(path)}: must be {expected}, got null."
        )

    if types:
        if coerce:
            coerced: Any = None
            matched = False
            for candidate in types:
                try:
                    coerced = _coerce_scalar(value, candidate, path)
                    matched = True
                    break
                except ToolValidationError:
                    continue
            if not matched:
                expected = " or ".join(_TYPE_LABELS.get(item, item) for item in types)
                raise ToolValidationError(
                    f"Invalid argument{_display_path(path)}: must be {expected}, "
                    f"got {_json_type(value)}."
                )
            value = coerced
        else:
            current = _json_type(value)
            if current not in types and not (
                current == "integer" and "number" in types
            ):
                expected = " or ".join(_TYPE_LABELS.get(item, item) for item in types)
                raise ToolValidationError(
                    f"Invalid argument{_display_path(path)}: must be {expected}, "
                    f"got {current}."
                )

    if "enum" in schema and isinstance(schema.get("enum"), (list, tuple)):
        allowed = list(schema["enum"])
        if value not in allowed:
            rendered = ", ".join(str(item) for item in allowed)
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be one of: {rendered}."
            )
    if "const" in schema and value != schema["const"]:
        raise ToolValidationError(
            f"Invalid argument{_display_path(path)}: must equal {schema['const']!r}."
        )

    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be at least "
                f"{schema['minLength']} character(s)."
            )
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be at most "
                f"{schema['maxLength']} character(s)."
            )
        pattern = schema.get("pattern")
        if isinstance(pattern, str):
            try:
                matched = re.search(pattern, value) is not None
            except re.error:
                matched = True
            if not matched:
                raise ToolValidationError(
                    f"Invalid argument{_display_path(path)}: does not match required pattern."
                )

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(schema.get("minimum"), (int, float)) and value < schema["minimum"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be >= {schema['minimum']}."
            )
        if isinstance(schema.get("maximum"), (int, float)) and value > schema["maximum"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be <= {schema['maximum']}."
            )
        if (
            isinstance(schema.get("exclusiveMinimum"), (int, float))
            and value <= schema["exclusiveMinimum"]
        ):
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be > {schema['exclusiveMinimum']}."
            )
        if (
            isinstance(schema.get("exclusiveMaximum"), (int, float))
            and value >= schema["exclusiveMaximum"]
        ):
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must be < {schema['exclusiveMaximum']}."
            )

    if isinstance(value, Mapping):
        value = _validate_object(value, schema, path, coerce=coerce)
    elif isinstance(value, list):
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must contain at least "
                f"{schema['minItems']} item(s)."
            )
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            raise ToolValidationError(
                f"Invalid argument{_display_path(path)}: must contain at most "
                f"{schema['maxItems']} item(s)."
            )
        item_schema = schema.get("items")
        if item_schema is not None:
            value = [
                _validate_value(
                    item,
                    item_schema,
                    f"{path}[{index}]" if path else f"[{index}]",
                    required=True,
                    coerce=coerce,
                )
                for index, item in enumerate(value)
            ]
    return value


def _validate_object(
    value: Any,
    schema: Mapping[str, Any],
    path: str,
    *,
    coerce: bool = True,
) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ToolValidationError("Arguments must be a JSON object.")
    raw = dict(value)
    properties = schema.get("properties")
    properties = properties if isinstance(properties, Mapping) else {}
    required = schema.get("required")
    required_names = (
        [str(item) for item in required] if isinstance(required, (list, tuple)) else []
    )
    additional = schema.get("additionalProperties", True)

    missing = [name for name in required_names if name not in raw]
    if missing:
        location = f" at {path}" if path else ""
        raise ToolValidationError(
            f"Missing required argument(s){location}: {', '.join(missing)}."
        )

    unknown = sorted(
        name
        for name in raw
        if name not in properties
        and additional is not True
        and not isinstance(additional, Mapping)
    )
    if unknown:
        location = f" at {path}" if path else ""
        allowed = ", ".join(sorted(properties)) if properties else "(none)"
        raise ToolValidationError(
            f"Unknown argument(s){location}: {', '.join(unknown)}. Allowed: {allowed}."
        )

    normalized: dict[str, Any] = {}
    for key, item in raw.items():
        child_path = f"{path}.{key}" if path else key
        if key in properties:
            normalized[key] = _validate_value(
                item,
                properties[key],
                child_path,
                required=key in required_names,
                coerce=coerce,
            )
        elif isinstance(additional, Mapping):
            normalized[key] = _validate_value(
                item, additional, child_path, required=False, coerce=coerce
            )
        else:
            normalized[key] = copy.deepcopy(item)
    return normalized


def validate_tool_arguments(
    tool: Tool, arguments: Any, *, coerce: bool = True
) -> dict[str, Any]:
    """Validate model/nested arguments against a tool's JSON parameter schema.

    Validation is recursive for objects/arrays/enums/bounds and returns a copy
    with safe scalar coercions applied (for example numeric strings to integers
    and boolean strings to booleans). ``ToolValidationError`` carries a
    model-friendly message that can be returned directly to the model.
    """
    if not isinstance(arguments, Mapping):
        raise ToolValidationError("Arguments must be a JSON object.")
    schema = (
        tool.parameters if isinstance(tool.parameters, Mapping) else {"type": "object"}
    )
    return _validate_object(arguments, schema, "", coerce=coerce)


__all__ = ["ToolValidationError", "validate_tool_arguments"]
