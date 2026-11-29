"""Unit tests of the minimal JSON Schema checker used for docs/report-schema-v2.json."""

from __future__ import annotations

import pytest

from tests.json_schema_subset import validate


@pytest.mark.parametrize("kind, good, bad", [
    ("object", {}, []),
    ("array", [], {}),
    ("string", "x", 1),
    ("boolean", False, 0),
    ("null", None, 0),
    ("integer", 3, 3.5),
    ("number", 3.5, "3.5"),
])
def test_basic_types(kind, good, bad):
    assert validate(good, {"type": kind}) == []
    assert validate(bad, {"type": kind}) != []


@pytest.mark.parametrize("value", [True, False])
def test_bool_is_neither_integer_nor_number(value):
    assert validate(value, {"type": "integer"}) != []
    assert validate(value, {"type": "number"}) != []
    assert validate(value, {"type": "boolean"}) == []


def test_integer_is_a_number_and_type_lists():
    assert validate(2, {"type": "number"}) == []
    schema = {"type": ["integer", "null"]}
    assert validate(None, schema) == []
    assert validate(1, schema) == []
    assert validate(1.5, schema) != []


def test_enum_and_const_distinguish_bool_from_int():
    assert validate("qmc", {"enum": ["none", "qmc"]}) == []
    assert validate("control_variate", {"enum": ["none", "qmc"]}) != []
    assert validate(True, {"enum": [1, 2]}) != []
    assert validate(1, {"enum": [True]}) != []
    assert validate(2, {"const": 2}) == []
    assert validate(True, {"const": 1}) != []
    assert validate(3, {"const": 2}) != []


def test_required_and_additional_properties_false():
    schema = {"type": "object", "required": ["a"],
              "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
              "additionalProperties": False}
    assert validate({"a": 1}, schema) == []
    assert validate({"a": 1, "b": "x"}, schema) == []
    errors = validate({"b": "x"}, schema)
    assert any("missing required key 'a'" in e for e in errors)
    errors = validate({"a": 1, "c": 0}, schema)
    assert any("unexpected key 'c'" in e for e in errors)
    errors = validate({"a": "1"}, schema)
    assert errors and errors[0].startswith("$.a")


def test_additional_properties_schema_and_property_names():
    schema = {"type": "object", "propertyNames": {"enum": ["x", "y"]},
              "additionalProperties": {"type": "number"}}
    assert validate({"x": 1.0, "y": 2}, schema) == []
    assert validate({"x": "1"}, schema) != []
    assert validate({"z": 1.0}, schema) != []
    # additionalProperties absent: extra keys are allowed.
    assert validate({"anything": object()}, {"type": "object"}) == []


def test_numeric_bounds():
    assert validate(0, {"minimum": 0}) == []
    assert validate(-1e-12, {"minimum": 0}) != []
    assert validate(0, {"exclusiveMinimum": 0}) != []
    assert validate(1e-300, {"exclusiveMinimum": 0}) == []
    assert validate(1, {"maximum": 1}) == []
    assert validate(1.0000001, {"maximum": 1}) != []
    assert validate(1, {"exclusiveMaximum": 1}) != []
    assert validate(1.0, {"exclusiveMaximum": 1}) != []
    assert validate(0.999999, {"exclusiveMaximum": 1}) == []
    assert validate(None, {"type": ["number", "null"], "exclusiveMaximum": 0}) == []
    # Bounds apply only to numbers (a None SE passes "minimum").
    assert validate(None, {"type": ["number", "null"], "minimum": 0}) == []
    assert validate(True, {"minimum": 5}) == []  # bool is not a number


def test_arrays_items_and_min_items():
    schema = {"type": "array", "minItems": 1, "items": {"type": "integer"}}
    assert validate([1, 2], schema) == []
    assert validate([], schema) != []
    errors = validate([1, "x"], schema)
    assert errors == ["$[1]: expected ['integer'], got str"]


def test_any_of():
    schema = {"anyOf": [{"type": "null"}, {"type": "number", "minimum": 0}]}
    assert validate(None, schema) == []
    assert validate(1.0, schema) == []
    assert validate(-1.0, schema) != []
    assert validate("x", schema) != []


def test_local_refs_resolve_against_root():
    root = {"$defs": {"positive": {"type": "number", "exclusiveMinimum": 0},
                      "pair": {"type": "array", "items": {"$ref": "#/$defs/positive"}}},
            "type": "object", "properties": {"p": {"$ref": "#/$defs/pair"}}}
    assert validate({"p": [1.0, 2.0]}, root) == []
    errors = validate({"p": [1.0, 0.0]}, root)
    assert errors and errors[0].startswith("$.p[1]")


def test_non_local_ref_raises():
    with pytest.raises(ValueError, match="only local"):
        validate(1, {"$ref": "https://example.invalid/schema.json"})
    with pytest.raises(ValueError, match="only local"):
        validate(1, {"$ref": "#/definitions/x"})


@pytest.mark.parametrize("keyword, value", [
    ("pattern", "^a"), ("oneOf", [{"type": "null"}]), ("allOf", [{}]),
    ("maxItems", 1), ("format", "date"), ("not", {}), ("maxLength", 1),
    ("if", {}), ("patternProperties", {}), ("uniqueItems", True),
])
def test_unsupported_keyword_raises_even_when_nested(keyword, value):
    with pytest.raises(ValueError, match="unsupported schema keywords"):
        validate(1, {keyword: value})
    nested = {"type": "object", "properties": {"a": {keyword: value}}}
    with pytest.raises(ValueError, match=r"unsupported schema keywords at \$\.a"):
        validate({"a": 1}, nested)


def test_annotations_are_accepted():
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$id": "x",
              "title": "t", "description": "d", "$defs": {}, "type": "null"}
    assert validate(None, schema) == []


def test_type_mismatch_short_circuits_other_keywords():
    # A wrong type reports one error instead of cascading required/items errors.
    assert validate([], {"type": "object", "required": ["a", "b"]}) == \
        ["$: expected ['object'], got list"]


def _subschemas(schema):
    """Yield every subschema of ``schema`` (independent of the validator)."""
    yield schema
    for key in ("properties", "$defs"):
        for sub in schema.get(key, {}).values():
            yield from _subschemas(sub)
    for key in ("items", "additionalProperties", "propertyNames"):
        if isinstance(schema.get(key), dict):
            yield from _subschemas(schema[key])
    for sub in schema.get("anyOf", []):
        yield from _subschemas(sub)


def test_published_schema_uses_only_supported_keywords():
    """The validator only inspects branches present in an instance; walk all of them."""
    import json
    from pathlib import Path

    from tests import json_schema_subset

    schema = json.loads((Path(__file__).resolve().parents[1] / "docs" /
                         "report-schema-v2.json").read_text(encoding="utf-8"))
    used = set()
    for sub in _subschemas(schema):
        used |= set(sub)
        if "$ref" in sub:
            assert sub["$ref"].startswith("#/$defs/")
            assert sub["$ref"].split("/")[-1] in schema["$defs"]
    assert used <= json_schema_subset._SUPPORTED, sorted(used - json_schema_subset._SUPPORTED)
