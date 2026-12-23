"""Market configurations: validation, JSON round trip, JSON Schema and building."""

from typing import Any

import pytest
from pydantic import ValidationError

from barnet.market_config import MarketConfig

EXPLICIT: dict[str, Any] = {
    "topology": {
        "kind": "explicit",
        "buyers": ["b0", "b1"],
        "sellers": ["s0"],
        "links": [["b0", "s0"], ["b1", "s0"]],
    },
    "types": {"kind": "explicit", "v": {"b0": 1.0, "b1": 0.8}, "c": {"s0": 0.2}},
    "delta": 0.95,
}


def _with(**changes: Any) -> dict[str, Any]:
    return {**EXPLICIT, **changes}


def test_explicit_configuration_builds_the_described_market():
    market = MarketConfig.model_validate(EXPLICIT).build(run_seed=0)
    assert market.buyers == ("b0", "b1")
    assert market.sellers == ("s0",)
    assert market.links == (("b0", "s0"), ("b1", "s0"))
    assert dict(market.v) == {"b0": 1.0, "b1": 0.8}
    assert dict(market.c) == {"s0": 0.2}
    assert dict(market.delta) == {"b0": 0.95, "b1": 0.95, "s0": 0.95}


def test_configuration_records_market_kind_and_schema_version():
    dumped = MarketConfig.model_validate(EXPLICIT).model_dump(mode="json")
    assert dumped["kind"] == "buyer_seller"
    assert dumped["schema_version"] == 1


def test_configuration_round_trips_through_json():
    config = MarketConfig.model_validate(EXPLICIT)
    assert MarketConfig.model_validate_json(config.model_dump_json()) == config


def _kinds(schema: dict[str, Any], field: str) -> set[str]:
    def resolve(option: dict[str, Any]) -> dict[str, Any]:
        ref: str | None = option.get("$ref")
        return schema["$defs"][ref.rsplit("/", 1)[1]] if ref else option

    options = schema["properties"][field]["oneOf"]
    return {resolve(o)["properties"]["kind"]["const"] for o in options}


def test_json_schema_lists_the_registered_kinds():
    schema = MarketConfig.model_json_schema()
    assert {"explicit", "random_bipartite"} <= _kinds(schema, "topology")
    assert {"explicit", "uniform"} <= _kinds(schema, "types")


def test_unknown_topology_kind_is_rejected_listing_the_known_kinds():
    with pytest.raises(ValidationError, match=r"unknown kind 'ring'; known kinds: \[.*'explicit'"):
        MarketConfig.model_validate(_with(topology={"kind": "ring"}))


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError, match="extra"):
        MarketConfig.model_validate(_with(color="blue"))


def test_discount_factor_outside_the_unit_interval_is_rejected():
    with pytest.raises(ValidationError, match="delta"):
        MarketConfig.model_validate(_with(delta=1.0))


def test_invalid_explicit_link_is_rejected_at_validation():
    bad = {**EXPLICIT["topology"], "links": [["b0", "b1"]]}
    with pytest.raises(ValidationError, match="must join a buyer and a seller"):
        MarketConfig.model_validate(_with(topology=bad))


def test_missing_type_is_rejected_when_building():
    config = MarketConfig.model_validate(
        _with(types={"kind": "explicit", "v": {"b0": 1.0}, "c": {"s0": 0.2}})
    )
    with pytest.raises(ValueError, match="buyer 'b1' has no value"):
        config.build(run_seed=0)
