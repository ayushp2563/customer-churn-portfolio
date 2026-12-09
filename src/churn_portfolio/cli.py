"""Command-line entry points."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from churn_portfolio import __version__
from churn_portfolio.ab_test import run_ab_analysis
from churn_portfolio.data import DATA_SOURCE_DOC, DEFAULT_URL, download_churn_csv, load_churn_data
from churn_portfolio.eda import run_eda
from churn_portfolio.train import run_training_pipeline


def _default_paths() -> tuple[Path, Path, Path]:
    root = Path.cwd()
    data = root / "data" / "Telco-Customer-Churn.csv"
    reports = root / "reports"
    return root, data, reports


def cmd_download(args: argparse.Namespace) -> int:
    _, data_path, _ = _default_paths()
    output = getattr(args, "output", None)
    url = getattr(args, "url", DEFAULT_URL)
    if output:
        data_path = Path(output)
    path = download_churn_csv(data_path, url=url)
    print(f"Downloaded churn data to {path}")
    return 0


def cmd_eda(args: argparse.Namespace) -> int:
    _, data_path, reports = _default_paths()
    if getattr(args, "data", None):
        data_path = Path(args.data)
    if getattr(args, "reports", None):
        reports = Path(args.reports)
    df = load_churn_data(data_path)
    run_eda(df, reports)
    print(f"EDA figures written to {reports}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    _, data_path, reports = _default_paths()
    if getattr(args, "data", None):
        data_path = Path(args.data)
    if getattr(args, "reports", None):
        reports = Path(args.reports)
    seed = getattr(args, "seed", 42)
    results = run_training_pipeline(data_path, reports, random_state=seed)
    best = results["holdout_best_model"]["model"]
    auc = results["holdout_best_model"]["test_roc_auc"]
    print(f"Training complete. Best CV model: {best}, holdout ROC-AUC={auc:.4f}")
    print(f"Artifacts in {reports}")
    return 0


def cmd_ab(args: argparse.Namespace) -> int:
    _, _, reports = _default_paths()
    if getattr(args, "reports", None):
        reports = Path(args.reports)
    seed = getattr(args, "seed", 42)
    payload = run_ab_analysis(reports, random_state=seed)
    print(payload["results"]["interpretation"])
    print(f"Full report: {reports / 'ab_test_results.json'}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    cmd_download(args)
    cmd_eda(args)
    cmd_train(args)
    cmd_ab(args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Churn modeling and retention A/B test (portfolio project)",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Download IBM Telco churn CSV")
    p_dl.add_argument("--output", type=str, default=None)
    p_dl.add_argument("--url", type=str, default=DEFAULT_URL)
    p_dl.set_defaults(func=cmd_download)

    p_eda = sub.add_parser("eda", help="Run EDA and save charts")
    p_eda.add_argument("--data", type=str, default=None)
    p_eda.add_argument("--reports", type=str, default=None)
    p_eda.set_defaults(func=cmd_eda)

    p_tr = sub.add_parser("train", help="Train and compare churn models")
    p_tr.add_argument("--data", type=str, default=None)
    p_tr.add_argument("--reports", type=str, default=None)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.set_defaults(func=cmd_train)

    p_ab = sub.add_parser("ab-test", help="Simulated retention A/B analysis")
    p_ab.add_argument("--reports", type=str, default=None)
    p_ab.add_argument("--seed", type=int, default=42)
    p_ab.set_defaults(func=cmd_ab)

    p_all = sub.add_parser("all", help="download → eda → train → ab-test")
    p_all.add_argument("--seed", type=int, default=42)
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())