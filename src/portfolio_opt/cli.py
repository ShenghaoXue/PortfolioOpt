"""Command-line adapters for the same Python experiment plan."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from .budgets import NOTEBOOK_METHODS
from .components import notebook_pipeline
from .configuration import from_config, pipeline_config, read_config
from .reporting import compare_experiments, load_experiment


def _component(value):
    if value.startswith("{"):
        return json.loads(value)
    if value == "ARP_STD":
        return {"type": "active", "preset": "ARP_STD"}
    return {"type": value}


def _parser():
    parser = argparse.ArgumentParser(
        prog="portfolio-opt",
        description="Prepare, execute and compare labeled portfolio experiments.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for action, description in (
        ("validate", "Prepare all decisions without fitting"),
        ("run", "Run a fresh experiment and save its ledger"),
    ):
        plan = commands.add_parser(action, help=description, argument_default=argparse.SUPPRESS)
        plan.add_argument(
            "config",
            nargs="?",
            type=Path,
            default=None,
            help="JSON, YAML, TOML or a saved experiment directory",
        )
        plan.add_argument("--name")
        plan.add_argument("--output-dir")
        data = plan.add_mutually_exclusive_group()
        data.add_argument("--prices", type=Path)
        data.add_argument("--returns", type=Path)
        plan.add_argument("--asset-classes", type=json.loads, metavar="JSON")
        plan.add_argument("--initial-holdings", type=json.loads, metavar="JSON")
        plan.add_argument("--lookback", type=int)
        plan.add_argument("--fixed-start")
        plan.add_argument("--fixed-end")
        plan.add_argument("--rebalance", choices=["daily", "weekly", "biweekly", "monthly"])
        plan.add_argument("--rebalance-timing", choices=["period_end", "next_period_start"])
        for key in ("periods-per-year", "execution-lag"):
            plan.add_argument("--" + key, type=int)
        for key in ("buy-bps", "sell-bps", "initial-cash", "sharpe-rate"):
            plan.add_argument("--" + key, type=float)
        group = plan.add_argument_group(
            "pipeline settings", "Use an identifier or a JSON component object."
        )
        group.add_argument("--strategy", help="pipeline name, or the pipeline to override")
        group.add_argument("--preset", choices=NOTEBOOK_METHODS)
        group.add_argument("--pca", action="store_true", help="use the PCA path of --preset")
        for key in ("mean", "covariance", "forecast", "scenarios", "allocation", "budget"):
            group.add_argument("--" + key, type=_component, metavar="ID_OR_JSON")
        for key in ("min-assets", "signal-lookback", "covariance-lookback"):
            group.add_argument("--" + key, type=int)
        for key in (
            "cash",
            "cash-rate",
            "max-turnover",
            "max-budget-error",
            "budget-lower",
            "budget-upper",
        ):
            group.add_argument("--" + key, type=float)
        for side in ("lower", "upper"):
            group.add_argument("--class-" + side, action="append", metavar="CLASS=WEIGHT")
    show = commands.add_parser("show", help="Display saved results without opening the market data")
    show.add_argument("path", type=Path)
    compare = commands.add_parser("compare", help="Rebase saved runs on common dates")
    compare.add_argument("paths", nargs="+", type=Path)
    return parser


def _merge_component(plan, key, value):
    old = plan.get(key)
    plan[key] = {**old, **value} if old and old.get("type") == value.get("type") else value


def _override_pipeline(plan: dict, flags: dict) -> None:
    pipelines = plan.setdefault("pipelines", [])
    name = flags.pop("strategy", None)
    if not pipelines:
        pipelines.append({"name": name or "strategy"})
    selected = next((p for p in pipelines if p["name"] == name), None)
    if selected is None:
        if len(pipelines) > 1:
            raise ValueError("specify an existing --strategy to override one of several pipelines")
        selected = pipelines[0]
        if name is not None:
            selected["name"] = name
    if "preset" in flags:
        preset = notebook_pipeline(
            flags.pop("preset"), pca=flags.pop("pca", False), name=selected["name"]
        )
        expanded = pipeline_config(preset)
        for key in ("allocation", "scenarios", "mean", "forecast", "covariance"):
            selected[key] = expanded[key]
    if "pca" in flags:
        raise ValueError("--pca requires --preset")
    for key in ("allocation", "mean", "covariance", "scenarios", "forecast"):
        if key in flags:
            _merge_component(selected, key, flags.pop(key))
    if "budget" in flags:
        if not selected.get("allocation"):
            raise ValueError("--budget needs an allocation")
        _merge_component(selected["allocation"], "budget", flags.pop("budget"))
    for side in ("lower", "upper"):
        if f"budget_{side}" in flags:
            budget = selected.get("allocation", {}).get("budget")
            if not budget or budget["type"] != "active":
                raise ValueError("budget bounds require --budget active or --preset ARP_STD")
            budget[side] = flags.pop(f"budget_{side}")
        for spec in flags.pop(f"class_{side}", []):
            name, sep, value = spec.rpartition("=")
            if not sep or not name:
                raise ValueError("class limits require CLASS=WEIGHT")
            bounds = selected.setdefault("constraints", {}).setdefault("class_bounds", {})
            bounds.setdefault(name, {})[side] = float(value)
    if "max_turnover" in flags:
        selected.setdefault("constraints", {})["max_turnover"] = flags.pop("max_turnover")
    for flag, key in (("cash", "weight"), ("cash_rate", "annual_rate")):
        if flag in flags:
            selected.setdefault("cash", {"type": "fixed"})[key] = flags.pop(flag)
    selected.update(flags)


def experiment_from_args(args: argparse.Namespace):
    flags = vars(args).copy()
    flags.pop("command")
    file = flags.pop("config", None)
    if file is not None and file.is_dir():
        file /= "config.json"
    plan = read_config(file) if file is not None else {}
    for name in ("prices", "returns"):
        if name in flags:
            plan.pop("prices", None)
            plan.pop("returns", None)
            plan[name] = str(flags.pop(name).expanduser().resolve())
    for key in (
        "name",
        "output_dir",
        "asset_classes",
        "initial_holdings",
        "rebalance",
        "rebalance_timing",
        "periods_per_year",
        "execution_lag",
        "buy_bps",
        "sell_bps",
        "initial_cash",
        "sharpe_rate",
    ):
        if key in flags:
            plan[key] = flags.pop(key)
    if "fixed_start" in flags or "fixed_end" in flags:
        if "lookback" in flags or not {"fixed_start", "fixed_end"} <= flags.keys():
            raise ValueError("fixed training needs both dates and no --lookback")
        plan["training"] = dict(
            type="fixed", start=flags.pop("fixed_start"), end=flags.pop("fixed_end")
        )
    if "lookback" in flags:
        plan["training"] = dict(type="rolling", observations=flags.pop("lookback"))
    if flags or not plan.get("pipelines"):
        _override_pipeline(plan, flags)
    return from_config(plan, base_dir=file.parent if file is not None else None)


def _show(result):
    info = result.manifest
    print(f"{info['name']}  {result.path}")
    print(info["input"]["type"], info["input"]["fingerprint"])
    print(info["exit_assumption"])
    for name, r in info["strategies"].items():
        print(name, r["status"], r["failure"] or "")
    print(info["evaluation"] if info["evaluation"]["observations"] else info["comparison"])
    if not result.performance.empty:
        print(result.performance.to_string())
    for name, reasons in info["undefined_metrics"].items():
        if reasons:
            print(name, reasons)
    if isinstance(info.get("plots"), str):
        print(info["plots"])


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "show":
            _show(load_experiment(args.path))
        elif args.command == "compare":
            result = compare_experiments(*args.paths)
            print(result.message)
            print("Market fingerprints", json.dumps(result.fingerprints))
            for name, assumption in result.exit_assumptions.items():
                print(name, assumption)
            if not result.differences.empty:
                print("Differing assumptions")
                print(result.differences.to_string())
            if not result.performance.empty:
                print(result.performance.to_string())
            for (experiment, strategy), reasons in result.undefined_metrics.items():
                if reasons:
                    print(experiment, strategy, reasons)
        else:
            study = experiment_from_args(args)
            if args.command == "validate":
                ready = study.validate()
                print(
                    json.dumps(
                        {
                            "config": ready.config,
                            "fingerprint": ready.market.fingerprint,
                            "warnings": ready.warnings,
                            "skipped": ready.skipped,
                            "decisions": {k: len(v.decisions) for k, v in ready.pipelines.items()},
                        },
                        indent=2,
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                )
            else:
                _show(study.run())
        return 0
    except (ValueError, TypeError, OSError, KeyError, yaml.YAMLError) as exc:
        print(f"portfolio-opt error: {exc}", file=sys.stderr)
        return 2
