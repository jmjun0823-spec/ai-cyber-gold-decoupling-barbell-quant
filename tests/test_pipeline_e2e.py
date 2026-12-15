from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

from src.pipeline_workflow import run_pipeline


def test_end_to_end_pipeline_and_all_18_claims_verified(tmp_path: Path) -> None:
    out_dir = tmp_path / "outputs"
    res = run_pipeline(config_path="config/study_config.yaml", output_dir=str(out_dir))

    claims_df = res["claims_df"]
    failed = claims_df[~claims_df["verified"]]
    assert failed.empty, f"Failed claims detected:\n{failed[['claim_id', 'claim', 'key_metric']]}"
    assert len(claims_df) == 18

    # all_gold_cyber_claims_verification.csv 스키마 및 전수 검증 확인
    claims_csv_path = out_dir / "all_gold_cyber_claims_verification.csv"
    assert claims_csv_path.exists()
    loaded_claims = pd.read_csv(claims_csv_path)
    assert list(loaded_claims.columns) == ["claim_id", "section", "claim", "key_metric", "verified", "status"]
    assert loaded_claims["verified"].all()
    assert (loaded_claims["status"] == "VERIFIED").all()

    expected_files = [
        "historical_gold_cyber_panel.csv",
        "mc_gold_cyber_stress_paths.csv",
        "all_gold_cyber_claims_verification.csv",
        "gold_barbell_verification_summary.md",
        "chart_1_macro_regime_and_cyber_premium_2005_2026.png",
        "chart_2_microstructure_collapse_and_h0_rejection.png",
        "chart_3_custody_vs_possession_and_friction_amortization.png",
        "chart_4_barbell_portfolio_backtest_2005_2026.png",
    ]
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty artifact: {fname}"

    if shutil.which("Rscript"):
        r_summary_file = out_dir / "gold_barbell_r_summary.txt"
        subprocess.run(
            [
                "Rscript",
                "r_analytics/gold_barbell_cross_validation.R",
                str(out_dir / "mc_gold_cyber_stress_paths.csv"),
                str(r_summary_file),
            ],
            check=True,
        )
        res_r = run_pipeline(
            config_path="config/study_config.yaml",
            output_dir=str(out_dir),
            r_summary=str(r_summary_file),
        )
        assert res_r["stats_dict"]["r_cross_val_match"] is True
        assert res_r["stats_dict"]["r_cross_val_diff_pctp"] < 1e-3
