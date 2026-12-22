"""Acceptance checks across language adapters and saved runs, entirely offline."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml

import portfolio_opt as po
from portfolio_opt import cli
from portfolio_opt import experiment as experiments


@pytest.fixture
def panel():
    rng = np.random.default_rng(172)
    data = rng.normal(0.0005, 0.012, (325, 3))
    return pd.DataFrame(
        data, index=pd.bdate_range("2023-01-02", periods=len(data)), columns=list("ABC")
    )


CLASSES = {"A": "Equity", "B": "Equity", "C": "Bonds"}


def _study(source, kind="prices", **kwargs):
    strategy = po.Pipeline(
        name="risk_budget",
        covariance=po.LedoitWolf(),
        allocation=po.RiskParity(budget=po.EqualBudget()),
        cash=po.FixedCash(weight=0.1, annual_rate=0.02),
        constraints=po.Constraints(class_bounds={"Equity": {"lower": 0.2, "upper": 0.6}}),
    )
    return po.Experiment(
        name="monthly_risk",
        **{kind: source},
        asset_classes=CLASSES,
        pipelines=[strategy],
        training=po.Rolling(252),
        rebalance="monthly",
        rebalance_timing="next_period_start",
        **kwargs,
    )


def _files(folder, kind):
    spec = {
        "name": "monthly_risk",
        kind: "closes.csv",
        "asset_classes": CLASSES,
        "training": {"type": "rolling", "observations": 252},
        "rebalance": "monthly",
        "rebalance_timing": "next_period_start",
        "pipelines": [
            {
                "name": "risk_budget",
                "covariance": {"type": "ledoit_wolf"},
                "allocation": {"type": "risk_parity", "budget": {"type": "equal"}},
                "cash": {"type": "fixed", "weight": 0.10, "annual_rate": 0.02},
                "constraints": {"class_bounds": {"Equity": {"lower": 0.20, "upper": 0.60}}},
            }
        ],
    }
    toml = f"""name = "monthly_risk"
{kind} = "closes.csv"
asset_classes = {{ A = "Equity", B = "Equity", C = "Bonds" }}
training = {{ type = "rolling", observations = 252 }}
rebalance = "monthly"
rebalance_timing = "next_period_start"
[[pipelines]]
name = "risk_budget"
covariance = {{ type = "ledoit_wolf" }}
allocation = {{ type = "risk_parity", budget = {{ type = "equal" }} }}
cash = {{ type = "fixed", weight = 0.10, annual_rate = 0.02 }}
[pipelines.constraints.class_bounds.Equity]
lower = 0.20
upper = 0.60
"""
    for ext, value in [("json", json.dumps(spec)), ("yml", yaml.safe_dump(spec)), ("toml", toml)]:
        path = folder / f"plan.{ext}"
        path.write_text(value)
        yield path


def _cli(*argv):
    return cli.experiment_from_args(cli._parser().parse_args(["run", *map(str, argv)]))


@pytest.mark.parametrize("kind", ["prices", "returns"])
def test_python_files_and_flags_agree(panel, tmp_path, kind):
    source = tmp_path / "closes.csv"
    x = (1 + panel).cumprod() if kind == "prices" else panel
    x.to_csv(source)
    python = _study(source, kind)
    config = python.to_config()
    run = python.run(save=False)
    assert run.benchmark.status == "success"
    options = [
        "--name",
        "monthly_risk",
        "--" + kind,
        source,
        "--strategy",
        "risk_budget",
        "--asset-classes",
        json.dumps(CLASSES),
        "--covariance",
        "ledoit_wolf",
        "--allocation",
        "risk_parity",
        "--budget",
        "equal",
        "--lookback",
        252,
        "--rebalance",
        "monthly",
        "--rebalance-timing",
        "next_period_start",
        "--cash",
        0.1,
        "--cash-rate",
        0.02,
        "--class-lower",
        "Equity=0.20",
        "--class-upper",
        "Equity=0.60",
    ]
    plans = [_cli(*options)]
    for path in _files(tmp_path, kind):
        plans.append(po.Experiment.from_config(path))
    for other in plans:
        assert other.to_config() == config
        result = other.run(save=False)
        pd.testing.assert_frame_equal(result.performance, run.performance)
        pd.testing.assert_frame_equal(
            result.strategies["risk_budget"].fills, run.strategies["risk_budget"].fills
        )
        assert result.manifest["input"]["type"] == kind
        assert (
            result.manifest["input"]["fingerprint"] == _study(x, kind).validate().market.fingerprint
        )
    weights = run.strategies["risk_budget"].targets
    assert weights.sum(axis=1).between(0.9 - 1e-7, 0.9 + 1e-7).all()
    assert (weights.A + weights.B).between(0.2 - 1e-7, 0.6 + 1e-7).all()


def test_cli_market_replacement_validates_source_and_resolved_plan(tmp_path, panel, capsys):
    panel.to_csv(tmp_path / "other.csv")
    path = next(_files(tmp_path, "prices"))
    override = _cli(
        path, "--returns", tmp_path / "other.csv", "--cash", 0, "--class-upper", "Equity=.75"
    )
    config = override.to_config()
    assert "prices" not in config and "returns" in config
    assert config["pipelines"][0]["cash"] == {"type": "fixed", "weight": 0.0, "annual_rate": 0.02}
    assert config["pipelines"][0]["constraints"]["class_bounds"]["Equity"] == {
        "lower": 0.2,
        "upper": 0.75,
    }
    for bad in [dict(prices=panel, returns=panel), {}]:
        with pytest.raises(ValueError, match="exactly one"):
            po.Experiment("bad", [po.Pipeline("ok", po.EqualWeight())], **bad).validate()
        with pytest.raises(ValueError, match="exactly one"):
            po.from_config(bad)
    spec = json.loads(path.read_text())
    spec["returns"] = "conflict.csv"
    path.write_text(json.dumps(spec))
    assert cli.main(["validate", str(path), "--returns", str(tmp_path / "other.csv")]) == 2
    assert "exactly one" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _cli("--prices", "a", "--returns", "b")
    malicious = tmp_path / "bad.yaml"
    malicious.write_text("!!python/object:builtins.object {}")
    with pytest.raises(yaml.YAMLError):
        po.from_config(malicious)


def test_prepares_once_and_invalidates_on_mutation(monkeypatch, panel):
    calls = []
    original = experiments._prepare

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(experiments, "_prepare", count)
    s = _study(panel, "returns")
    s.pipelines.append(po.Pipeline("second", po.EqualWeight()))
    ready = s.validate()
    assert s.validate() is ready
    r = s.run(save=False)
    assert len(calls) == 1
    direct = _study(panel, "returns")
    direct.pipelines = s.pipelines
    pd.testing.assert_frame_equal(r.performance, direct.run(save=False).performance)
    assert len(calls) == 2
    s.buy_bps = 2.0
    assert s.validate() is not ready
    panel.iloc[0, 0] += 0.001
    assert s.validate().market.fingerprint != ready.market.fingerprint
    assert len(calls) == 4


def test_cli_persistence_read_only_reload_and_replay(tmp_path, panel, capsys):
    path = next(_files(tmp_path, "returns"))
    source = tmp_path / "closes.csv"
    panel.to_csv(source)
    args = [str(path), "--output-dir", str(tmp_path)]
    assert cli.main(["validate", *args]) == 0
    assert not (tmp_path / "monthly_risk").exists()
    assert json.loads(capsys.readouterr().out)["skipped"] == {}
    assert cli.main(["run", *args]) == 0
    folder = tmp_path / "monthly_risk"
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert cli.main(["run", *args]) == 2
    assert before == {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    assert "different experiment name" in capsys.readouterr().err
    assert cli.main(["run", str(folder), "--name", "variant", "--sell-bps", "2"]) == 0
    source.unlink()
    assert cli.main(["show", str(folder)]) == 0
    assert cli.main(["compare", str(folder), str(tmp_path / "variant")]) == 0
    assert "sell_bps" in capsys.readouterr().out
    result = po.load_experiment(folder)
    assert len(result.performance.columns) == 6
    assert set(result.strategies) == {"risk_budget"}
    assert "look-ahead" in result.manifest["exit_assumption"]
    for strategy in [result.strategies["risk_budget"], result.benchmark]:
        for table in strategy.tables:
            assert isinstance(strategy.tables[table], pd.DataFrame)
        daily = strategy.daily
        r = daily.net_return.to_numpy()
        annual = 252
        nav = (1 + r).cumprod()
        vol = np.std(r, ddof=1) * np.sqrt(annual)
        growth = nav[-1] ** (annual / len(r)) - 1
        peak = np.maximum.accumulate(np.r_[1.0, nav])[1:]
        risk_free = strategy.config["cash"]["annual_rate"]
        expected = [
            nav[-1] - 1,
            growth,
            vol,
            daily.turnover.sum() * annual / len(r),
            (annual * r.mean() - risk_free) / vol,
            growth / abs((nav / peak - 1).min()),
        ]
        label = "risk_budget" if strategy is not result.benchmark else "benchmark/equal_weight"
        np.testing.assert_allclose(result.performance.loc[label], expected)
    if isinstance(result.manifest["plots"], list):
        for name in ("nav", "drawdown", "allocation"):
            assert (folder / "summary" / f"{name}.png").read_bytes().startswith(b"\x89PNG")


def test_memory_plan_rebind_and_comparison(panel, tmp_path):
    s = _study(panel, "returns", output_dir=tmp_path)
    raw = s.run()
    saved = po.load_experiment(raw.path)
    assert saved.config["returns"] == {
        "source": "memory",
        "fingerprint": saved.manifest["input"]["fingerprint"],
    }
    with pytest.raises(ValueError, match="rebind"):
        saved.replay("other")
    second = saved.replay("second", returns=panel.iloc[20:])
    result = second.run(save=False)
    comparison = po.compare_experiments(saved, result)
    assert comparison.evaluation == result.manifest["evaluation"]
    assert len(set(comparison.fingerprints.values())) == 2
    common = saved.benchmark.daily.loc[result.benchmark.daily.index]
    assert comparison.performance.loc[
        ("monthly_risk", "benchmark/equal_weight"), "total_return"
    ] == pytest.approx((1 + common.net_return).prod() - 1)
    third = saved.replay("third", returns=panel.set_axis(panel.index + pd.Timedelta(days=5000)))
    disjoint = po.compare_experiments(saved, third.run(save=False))
    assert disjoint.performance.empty and "No shared" in disjoint.message


def test_metrics_follow_stored_periods_and_rates_and_configs_are_independent(panel, tmp_path):
    study = _study(panel, "returns", output_dir=tmp_path, periods_per_year=12, sharpe_rate=0.037)
    config = study.to_config()
    config["pipelines"][0]["cash"]["weight"] = 1.0
    result = study.run()
    assert result.config["pipelines"][0]["cash"]["weight"] == 0.1
    for run in [result, po.load_experiment(result.path)]:
        for key, strategy in [
            ("risk_budget", run.strategies["risk_budget"]),
            ("benchmark/equal_weight", run.benchmark),
        ]:
            np.testing.assert_allclose(strategy.metrics(), run.performance.loc[key])
            assert strategy.sharpe_rate == 0.037
            assert strategy.periods_per_year == 12
    result.config["pipelines"][0]["cash"]["weight"] = 0.0
    assert study.to_config()["pipelines"][0]["cash"]["weight"] == 0.1


def test_zero_risk_metrics_and_comparison_disclosures(tmp_path, capsys):
    panel = pd.DataFrame(0.0, index=pd.bdate_range("2025-09-01", periods=10), columns=["003", "NA"])
    p = po.Pipeline("all", po.EqualWeight())
    study = po.Experiment(
        "flat", [p], returns=panel, training=po.Rolling(3), rebalance="daily", output_dir=tmp_path
    )
    first = study.run()
    second = first.replay("short", returns=panel.iloc[:-1]).run()
    compared = po.compare_experiments(first.path, second.path)
    assert compared.performance[["sharpe", "calmar"]].isna().all().all()
    for reasons in compared.undefined_metrics.values():
        assert reasons == {"sharpe": "zero volatility", "calmar": "zero maximum drawdown"}
    assert compared.exit_assumptions == {
        run.config["name"]: run.manifest["exit_assumption"] for run in (first, second)
    }
    assert cli.main(["compare", str(first.path), str(second.path)]) == 0
    output = capsys.readouterr().out
    for end in panel.index[-2:]:
        assert f"Panel ends {end.date()}" in output
    assert "look-ahead" in output and "zero volatility" in output
    assert set(po.load_experiment(first.path).benchmark.fills.asset) == {"003", "NA"}


def test_invalid_numeric_change_cannot_reuse_a_validated_default(panel, tmp_path):
    study = _study(panel, "returns", output_dir=tmp_path)
    study.validate()
    study.sharpe_rate = float("nan")
    with pytest.raises(ValueError, match="sharpe_rate"):
        study.run()
    assert not (tmp_path / study.name).exists()
    study.sharpe_rate = None
    study.pipelines = [po.notebook_pipeline("ARP_STD")]
    study.validate()
    study.pipelines = [po.notebook_pipeline("ARP_STD", lower=np.nan)]
    with pytest.warns(UserWarning, match="finite"):
        assert "ARP_STD" in study.validate().skipped


def test_numpy_numeric_settings_save_as_native_json(panel, tmp_path):
    model = po.Bayesian(model="niw", seed=np.int64(23), draws=30, warmup=0, chains=2)
    study = po.Experiment(
        "native",
        [po.Pipeline("model", po.MinimumVariance(), forecast=model)],
        returns=panel.iloc[:22],
        training=po.Rolling(21),
        periods_per_year=np.int64(12),
        sharpe_rate=np.float32(0.04),
        rebalance="daily",
        output_dir=tmp_path,
    )
    run = po.load_experiment(study.run().path)
    assert run.manifest["seeds"] == {"model": 23}
    assert run.strategies["model"].sharpe_rate == pytest.approx(0.04)
    assert run.config["periods_per_year"] == 12
