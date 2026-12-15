from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from src.chart_builder import build_all_charts
from src.claims_verifier import verify_all_claims
from src.data_engine import generate_historical_panel, load_config, run_monte_carlo_cyber_stress
from src.portfolio_engine import build_friction_amortization_table, run_barbell_backtest


def parse_r_summary(r_summary_path: Path) -> Optional[Dict[str, float]]:
    if not r_summary_path.exists():
        return None
    text = r_summary_path.read_text(encoding="utf-8")
    m_mean = re.search(r"Mean Barbell Outperformance:\s*([+-]?\d+\.\d+)%p", text)
    m_t = re.search(r"t-stat:\s*([+-]?\d+\.\d+)", text)
    m_r2 = re.search(r"Adjusted R-squared:\s*([0-9.]+)", text)
    if not (m_mean and m_t):
        return None
    return {
        "r_mean_outperf_pctp": float(m_mean.group(1)),
        "r_t_stat": float(m_t.group(1)),
        "r_adj_r2": float(m_r2.group(1)) if m_r2 else float("nan"),
    }


def write_markdown_report(
    output_path: Path,
    cfg: Dict,
    panel: pd.DataFrame,
    claims_df: pd.DataFrame,
    perf_df: pd.DataFrame,
    friction_df: pd.DataFrame,
    stats_dict: Dict,
    r_metrics: Optional[Dict[str, float]],
) -> None:
    total = len(claims_df)
    verified = int(claims_df["verified"].sum())
    all_ok = verified == total

    md_claims = claims_df[["claim_id", "section", "claim", "key_metric", "status"]]
    lines = [
        f"# {cfg['study']['title']}",
        f"- **검증 무결성 감사(Audit)**: 총 `{total}`개 원문 명제 중 `{verified}`개 검증 완료 (`ALL_CLAIMS_VERIFIED = {all_ok}`)",
        f"- **분석 기간**: `{panel['date'].min().date()}` ~ `{panel['date'].max().date()}` (`{len(panel):,}` 영업일, 고정 시드 `{cfg['study']['random_seed']}`, `.shift(1)` 미래참조 차단)",
        "",
        "## 0. 원문 전체 18개 핵심 명제 1:1 검증 판정표",
        md_claims.to_markdown(index=False),
        "",
        "## 1. 금 자산 바벨(Barbell) 모델 및 대안 전략 22년 백테스트 (2005 ~ 2026)",
        perf_df.to_markdown(index=False),
        "",
        "## 2. 실물 골드바 초기 15% 마찰 비용 상각표 vs KRX 금현물",
        friction_df.to_markdown(index=False),
        "",
        "## 3. 2,000경로 몬테카를로 4대 복합 충격 Python-R 교차검증 요약",
        f"- **Python 평균 바벨 초과성과**: `+{stats_dict['mc_mean_outperf_pctp']:.4f}%p` (승률 `{stats_dict['mc_win_rate_pct']:.1f}%`, `t = {stats_dict['mc_t_stat']:.4f}`)",
    ]
    if r_metrics is not None:
        lines.extend(
            [
                f"- **R 독립 교차검증 (`gold_barbell_r_summary.txt`)**: Paths `{cfg['study']['mc_paths']}` | 평균 초과성과 `+{r_metrics['r_mean_outperf_pctp']:.4f}%p` | `t = {r_metrics['r_t_stat']:.4f}` | `Adjusted R² = {r_metrics['r_adj_r2']:.4f}`",
                f"- **Python-R 수치 오차**: `{stats_dict['r_cross_val_diff_pctp']:.6f}%p` (`CROSS_VALIDATION_MATCH = {stats_dict['r_cross_val_match']}`)",
            ]
        )
    else:
        lines.append("- **R 독립 교차검증**: `Rscript r_analytics/gold_barbell_cross_validation.R` 실행 후 `--r-summary` 옵션으로 재실행 시 자동 통합됩니다.")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    config_path: str = "config/study_config.yaml",
    output_dir: str = "outputs",
    r_summary: Optional[str] = None,
) -> Dict:
    cfg = load_config(config_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = generate_historical_panel(cfg)
    mc_df = run_monte_carlo_cyber_stress(cfg)
    perf_df, _, buffer_diag = run_barbell_backtest(panel, cfg)
    friction_df = build_friction_amortization_table(cfg)

    r_metrics = parse_r_summary(Path(r_summary)) if r_summary else None
    claims_df, stats_dict = verify_all_claims(
        panel, perf_df, friction_df, buffer_diag, mc_df, cfg, r_metrics
    )

    # 전체 산출물 저장 (18개 명제 검증 CSV 포함)
    panel.to_csv(out / "historical_gold_cyber_panel.csv", index=False)
    mc_df.to_csv(out / "mc_gold_cyber_stress_paths.csv", index=False)
    claims_df.to_csv(out / "all_gold_cyber_claims_verification.csv", index=False)
    build_all_charts(panel, perf_df, friction_df, stats_dict, out)
    write_markdown_report(
        out / "gold_barbell_verification_summary.md",
        cfg,
        panel,
        claims_df,
        perf_df,
        friction_df,
        stats_dict,
        r_metrics,
    )

    return {
        "claims_df": claims_df,
        "perf_df": perf_df,
        "buffer_diag": buffer_diag,
        "stats_dict": stats_dict,
        "r_metrics": r_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Cyber Gold Decoupling & Barbell Quant Pipeline")
    parser.add_argument("--config", default="config/study_config.yaml")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--r-summary", default=None)
    args = parser.parse_args()

    res = run_pipeline(args.config, args.output_dir, args.r_summary)
    verified = int(res["claims_df"]["verified"].sum())
    total = len(res["claims_df"])
    print(f"[PIPELINE COMPLETE] Verified {verified}/{total} claims -> {args.output_dir}")


if __name__ == "__main__":
    main()
