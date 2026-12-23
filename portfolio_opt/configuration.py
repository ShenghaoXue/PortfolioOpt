"""Shared, closed JSON representation for Python, YAML, TOML and CLI plans."""

import json
import tomllib
from collections.abc import Mapping
from dataclasses import fields
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ._validation import CSV_OPTIONS
from .black_litterman import View
from .components import REGISTRY, Dated, Pipeline, Shrinkage, identifier
from .constraints import Constraints


def _plain(value: Any, cache_key: bool = False) -> Any:
    """Encode numeric inputs by label. Market panels are handled separately."""
    if value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        # JSON represents missing numbers as null. The private validation
        # key must distinguish an invalid number from an omitted setting.
        return {"nonfinite": str(value)} if cache_key else None
    if isinstance(value, Dated):
        return {"as_of": _plain(value.values, cache_key)}
    if isinstance(value, pd.DataFrame):
        return {
            **({"date_index": True} if isinstance(value.index, pd.DatetimeIndex) else {}),
            **({"dtypes": list(map(str, value.dtypes))} if cache_key else {}),
            "index": _plain(value.index.tolist(), cache_key),
            "columns": _plain(value.columns.tolist(), cache_key),
            "data": _plain(value.to_numpy().tolist(), cache_key),
        }
    if isinstance(value, pd.Series):
        if not value.index.is_unique:
            raise ValueError("numeric vectors must have unique labels")
        encoded = _plain(value.to_dict(), cache_key)
        return {"dtype": str(value.dtype), "values": encoded} if cache_key else encoded
    if isinstance(value, Mapping):
        return {str(k): _plain(v, cache_key) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [_plain(v, cache_key) for v in value]
    if isinstance(value, np.generic):
        return _plain(value.item(), cache_key)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if type(value) is Constraints:
        if not isinstance(value.class_bounds, Mapping):
            raise ValueError("class_bounds must map asset classes to limits")
        config = {f.name: _plain(getattr(value, f.name), cache_key) for f in fields(value)}
        for sides in config["class_bounds"].values():
            if isinstance(sides, dict) and sides:
                sides.setdefault("lower", 0.0)
                sides.setdefault("upper", 1.0)
        return config
    if type(value) is View:
        return {f.name: _plain(getattr(value, f.name), cache_key) for f in fields(value)}
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    raise ValueError(f"unsupported input type {type(value).__name__}")


def _encode(group: str, component: Any, cache_key: bool) -> dict | None:
    if component is None:
        return None
    result = {"type": identifier(group, component)}
    if isinstance(component, Shrinkage):
        return result
    for f in fields(component):
        value = getattr(component, f.name)
        result[f.name] = (
            _encode("budget", value, cache_key) if f.name == "budget" else _plain(value, cache_key)
        )
    return result


def pipeline_config(pipeline: Pipeline, *, cache_key: bool = False) -> dict:
    if type(pipeline) is not Pipeline or type(pipeline.constraints) is not Constraints:
        raise ValueError("expected a built-in Pipeline and Constraints")
    config = {}
    for f in fields(pipeline):
        value = getattr(pipeline, f.name)
        config[f.name] = (
            _encode(f.name, value, cache_key) if f.name in REGISTRY else _plain(value, cache_key)
        )
    return config


def plan_config(study, fingerprint: str | None = None, *, cache_key: bool = False) -> dict:
    config = {}
    for f in fields(study):
        if not f.init:
            continue
        key = f.name
        value = getattr(study, key)
        if key in ("prices", "returns"):
            if value is None:
                continue
            if isinstance(value, pd.DataFrame):
                config[key] = {"source": "memory", "fingerprint": fingerprint}
            else:
                config[key] = str(Path(value).expanduser().resolve())
        elif key == "pipelines":
            config[key] = [pipeline_config(p, cache_key=cache_key) for p in value]
        elif key == "initial_cash" and value is None:
            config[key] = 1.0 if study.initial_holdings is None else 0.0
        elif key == "training":
            config[key] = _encode("training", value, cache_key)
        else:
            config[key] = _plain(value, cache_key)
    return config


def _load_values(value: Any, base: Path) -> Any:
    if not isinstance(value, Mapping):
        return value
    if set(value) == {"as_of"} and isinstance(value["as_of"], Mapping):
        return Dated({str(k): _load_values(v, base) for k, v in value["as_of"].items()})
    if set(value) == {"csv"} and isinstance(value["csv"], str):
        frame = pd.read_csv(
            base / Path(value["csv"]).expanduser(),
            dtype={0: str},
            keep_default_na=False,
            na_values=[""],
            **CSV_OPTIONS,
        )
        return frame.set_index(frame.columns[0])
    if set(value) == {"index", "columns", "data", "date_index"} and value["date_index"] is True:
        return pd.DataFrame(
            value["data"], index=pd.to_datetime(value["index"]), columns=value["columns"]
        )
    if set(value) == {"index", "columns", "data"}:
        return pd.DataFrame(**value)
    return {k: _load_values(v, base) for k, v in value.items()}


def _views(values: Any) -> Any:
    if isinstance(values, Dated):
        return Dated({k: _views(v) for k, v in values.values.items()})
    if not isinstance(values, Mapping):
        raise ValueError("views must map names to view specifications")
    return {k: View(**v) if isinstance(v, Mapping) else v for k, v in values.items()}


def decode_component(group: str, value: dict | None, base: Path) -> Any:
    if value is None:
        return None
    if not isinstance(value, Mapping) or value.get("type") not in REGISTRY[group]:
        raise ValueError(f"unknown or missing {group} identifier")
    spec = dict(value)
    kind = spec.pop("type")
    cls = REGISTRY[group][kind].cls
    if cls is Shrinkage:
        if spec:
            raise ValueError(f"{kind} takes no settings")
        return cls(kind)
    kwargs = {}
    for name, item in spec.items():
        if name == "budget":
            kwargs[name] = decode_component("budget", item, base)
        else:
            item = _load_values(item, base)
            kwargs[name] = _views(item) if name == "views" else item
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid {group} {kind}. {exc}") from exc


def _decode_pipeline(spec: dict, base: Path) -> Pipeline:
    values = dict(spec)
    for name, value in spec.items():
        if name in REGISTRY:
            values[name] = decode_component(name, value, base)
        elif name == "constraints":
            values[name] = Constraints(**_load_values(value, base))
    return Pipeline(**values)


def _validate_market_keys(plan: Mapping, *, allow_missing: bool = False) -> None:
    supplied = set(plan).intersection({"returns", "prices"})
    if len(supplied) > 1 or (not supplied and not allow_missing):
        raise ValueError("supply exactly one of prices or returns")


def read_config(path: str | Path) -> dict:
    """Read the plan without opening the market files or running an estimator."""
    path = Path(path).expanduser()
    with path.open("rb") as handle:
        match path.suffix.lower():
            case ".json":
                plan = json.load(handle)
            case ".toml":
                plan = tomllib.load(handle)
            case ".yaml" | ".yml":
                plan = yaml.safe_load(handle)
            case _:
                raise ValueError("configuration must be JSON, YAML or TOML")
    if not isinstance(plan, dict):
        raise ValueError("expected a configuration object")
    _validate_market_keys(plan, allow_missing=True)
    return plan


def from_config(
    config: Mapping | str | Path,
    *,
    name: str | None = None,
    prices=None,
    returns=None,
    base_dir: str | Path | None = None,
):
    """Resolve a plan, optionally rebinding a market panel and changing the run name."""
    from .experiment import Experiment

    if isinstance(config, (str, Path)):
        base = Path(config).expanduser().resolve().parent
        raw = read_config(config)
    else:
        base = Path(base_dir or ".").resolve()
        raw = dict(config)
    _validate_market_keys(raw, allow_missing=True)
    if name is not None:
        raw["name"] = name
    if prices is not None or returns is not None:
        if prices is not None and returns is not None:
            raise ValueError("supply exactly one of prices or returns")
        raw.pop("prices", None)
        raw.pop("returns", None)
        raw["prices" if prices is not None else "returns"] = (
            prices if prices is not None else returns
        )
    _validate_market_keys(raw)
    key = "prices" if "prices" in raw else "returns"
    if raw[key] is None:
        raise ValueError("supply exactly one of prices or returns")
    if isinstance(raw[key], Mapping):
        raise ValueError(f"rebind the in-memory {key} panel to replay this plan")
    if isinstance(raw[key], (str, Path)):
        raw[key] = (base / Path(raw[key]).expanduser()).resolve()
    try:
        if "training" in raw:
            raw["training"] = decode_component("training", raw["training"], base)
        raw["pipelines"] = [_decode_pipeline(item, base) for item in raw["pipelines"]]
        if "initial_holdings" in raw:
            raw["initial_holdings"] = _load_values(raw["initial_holdings"], base)
        return Experiment(**raw)
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid experiment configuration. {exc}") from exc
