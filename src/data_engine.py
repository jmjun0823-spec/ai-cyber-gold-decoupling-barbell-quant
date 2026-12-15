from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import yaml


def load_config(config_path: str | Path = "config/study_config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_historical_panel(cfg: Dict[str, Any]) -> pd.DataFrame:
    """2005-2026(22년, 5,726영업일) 매크로·AI 사이버 미시구조·글로벌 수급 일간 패널 생성."""
    study = cfg["study"]
    mc_cfg = cfg["macro_and_cyber"]
    cost_cfg = cfg["friction_and_costs"]

    rng = np.random.default_rng(study["random_seed"])
    dates = pd.bdate_range(study["start_date"], study["end_date"], freq=study["freq"])
    n = len(dates)

    # 1. 전통적 매크로 변수: TIPS 실질금리 변화(bp), 기대인플레이션 변화(bp), 달러 인덱스(DXY) 수익률
    tips_chg_bp = np.zeros(n)
    for t in range(1, n):
        tips_chg_bp[t] = 0.12 * tips_chg_bp[t - 1] + rng.normal(0.0, 4.1)
    infl_exp_chg_bp = rng.normal(0.0, 2.8, n) - 0.25 * tips_chg_bp
    dxy_ret = rng.normal(0.00004, 0.0048, n) + 0.00035 * tips_chg_bp

    # 2. AI 기반 사이버 위협 지수 (AR(1) + 테일 점프 프로세스)
    cyber_raw = np.zeros(n)
    for t in range(1, n):
        jump = rng.uniform(2.2, 4.6) if rng.random() < 0.0085 else 0.0
        cyber_raw[t] = 0.78 * cyber_raw[t - 1] + rng.normal(0.0, 0.55) + jump
    cyber_z = (cyber_raw - cyber_raw.mean()) / cyber_raw.std()

    z_thresh = float(mc_cfg["cyber_tail_z_threshold"])
    cyber_tail = cyber_z > z_thresh
    excess_z = np.maximum(cyber_z - z_thresh, 0.0)

    # 3. 글로벌 수급 이원화: 중앙은행 금 본국 송환 & 기관 할당 계좌(Allocated Account) 구조적 확대
    year_frac = np.linspace(0.0, 1.0, n)
    cb_repatriation_idx = (
        0.35 + 0.55 / (1.0 + np.exp(-8.0 * (year_frac - 0.70))) + rng.normal(0.0, 0.025, n)
    )
    allocated_pref_ratio = np.clip(
        0.32 + 0.48 * cb_repatriation_idx + rng.normal(0.0, 0.02, n), 0.25, 0.95
    )

    # 4. 6단계 중개 체인(Intermediary Chain) 장애 누적 리스크 vs 실물 직접 점유(0%)
    k_nodes = int(mc_cfg["intermediary_chain_nodes"])
    p_node_normal = 0.0004
    p_node_tail = float(mc_cfg["node_tail_failure_prob"])
    p_node_t = np.where(
        cyber_tail, np.clip(p_node_tail * (1.0 + 0.55 * excess_z), 0.01, 0.25), p_node_normal
    )
    chain_failure_prob_pct = (1.0 - np.power(1.0 - p_node_t, k_nodes)) * 100.0

    # 5. 미시구조 3단계 차익거래 붕괴 메커니즘
    # [1단계] LP/AP 호가 철수 (Bid-Ask 폭증 & AP 차익거래 가동률 급락 & ETF 환금성 제약)
    lp_spread_bp = np.clip(
        np.where(
            cyber_tail,
            18.0 + 38.0 * excess_z + rng.normal(0.0, 3.8, n),
            3.2 + rng.normal(0.0, 0.45, n),
        ),
        1.5,
        None,
    )
    ap_arb_capacity_pct = np.where(
        cyber_tail,
        np.clip((0.82 - 0.30 * excess_z + rng.normal(0.0, 0.04, n)) * 100.0, 8.0, 85.0),
        np.clip((0.985 + rng.normal(0.0, 0.008, n)) * 100.0, 93.0, 100.0),
    )
    etf_liquidity_friction_pct = np.where(
        cyber_tail,
        np.clip(18.0 + 28.0 * excess_z + rng.normal(0.0, 3.0, n), 10.0, 95.0),
        np.clip(0.8 + rng.normal(0.0, 0.2, n), 0.2, 2.0),
    )

    # [2단계] 장부상 금 투매 (Paper Sell-off): 운영 리스크 할인율(Delta_cyber, NAV 대비 할인 %)
    delta_cyber_pct = np.where(
        cyber_tail,
        -(0.95 + 1.45 * excess_z + rng.normal(0.0, 0.22, n)),
        rng.normal(0.0, 0.035, n),
    )
    delta_cyber_pct = np.where(cyber_tail, np.minimum(delta_cyber_pct, -0.35), delta_cyber_pct)
    ap_tracking_err_pct = np.abs(delta_cyber_pct)

    # [3단계] 실물 시장 공급 병목 (Physical Squeeze): 오프라인 실물 프리미엄(%)
    phys_squeeze_pct = np.where(
        cyber_tail,
        1.35 + 1.85 * excess_z + 0.85 * cb_repatriation_idx + rng.normal(0.0, 0.28, n),
        0.08 + 0.22 * cb_repatriation_idx + rng.normal(0.0, 0.03, n),
    )

    # 시스템 신뢰 리스크 프리미엄: P_실물 = P_장부(ETF) + Pi_사이버
    pi_cyber_pct = phys_squeeze_pct - delta_cyber_pct

    # 6. 기초 금 현물 펀더멘털 수익률 및 자산군별 일간 수익률
    base_gold_ret = (
        0.00046
        - 0.00118 * tips_chg_bp
        + 0.00055 * infl_exp_chg_bp
        - 0.52 * dxy_ret
        + rng.normal(0.0, 0.0066, n)
    )
    d_delta = np.diff(delta_cyber_pct / 100.0, prepend=0.0)
    d_phys = np.diff(phys_squeeze_pct / 100.0, prepend=0.0)

    etf_daily_fee = float(cost_cfg["paper_etf_expense_annual"]) / 252.0
    alloc_daily_fee = float(cost_cfg["allocated_fee_annual"]) / 252.0
    lev_daily_drag = float(cost_cfg["lev2x_financing_drag_daily"])
    rf_daily = float(mc_cfg["risk_free_annual"]) / 252.0

    paper_etf_ret = base_gold_ret + d_delta - etf_daily_fee
    phys_gold_ret = base_gold_ret + d_phys
    allocated_inst_ret = base_gold_ret + 0.75 * d_phys - alloc_daily_fee
    krx_gold_ret = base_gold_ret + 0.40 * d_delta + 0.30 * d_phys - (etf_daily_fee * 0.35)
    lev2x_gold_ret = 2.0 * paper_etf_ret - lev_daily_drag
    cash_ret = np.full(n, rf_daily)

    return pd.DataFrame(
        {
            "date": dates,
            "tips_chg_bp": tips_chg_bp,
            "infl_exp_chg_bp": infl_exp_chg_bp,
            "dxy_ret": dxy_ret,
            "cyber_stress_z": cyber_z,
            "is_cyber_tail": cyber_tail.astype(int),
            "cb_repatriation_idx": cb_repatriation_idx,
            "allocated_pref_ratio": allocated_pref_ratio,
            "chain_failure_prob_pct": chain_failure_prob_pct,
            "lp_spread_bp": lp_spread_bp,
            "ap_arb_capacity_pct": ap_arb_capacity_pct,
            "etf_liquidity_friction_pct": etf_liquidity_friction_pct,
            "ap_tracking_err_pct": ap_tracking_err_pct,
            "delta_cyber_pct": delta_cyber_pct,
            "phys_squeeze_pct": phys_squeeze_pct,
            "pi_cyber_pct": pi_cyber_pct,
            "base_gold_ret": base_gold_ret,
            "paper_etf_ret": paper_etf_ret,
            "phys_gold_ret": phys_gold_ret,
            "allocated_inst_ret": allocated_inst_ret,
            "krx_gold_ret": krx_gold_ret,
            "lev2x_gold_ret": lev2x_gold_ret,
            "cash_ret": cash_ret,
        }
    )


def run_monte_carlo_cyber_stress(cfg: Dict[str, Any]) -> pd.DataFrame:
    """4대 복합 충격(실질금리, AI 사이버 위협, LP 유동성 경색, 실물 병목) 2,000경로 몬테카를로 시뮬레이션."""
    n_paths = int(cfg["study"]["mc_paths"])
    rng = np.random.default_rng(int(cfg["study"]["random_seed"]) + 2026)

    tips_shock = rng.normal(1.2, 0.9, n_paths)
    cyber_threat_idx = np.clip(rng.normal(2.4, 0.85, n_paths), 0.3, 6.0)
    lp_liquidity_crunch = np.clip(0.55 * cyber_threat_idx + rng.normal(0.8, 0.55, n_paths), 0.2, 5.5)
    phys_supply_bottleneck = np.clip(0.50 * cyber_threat_idx + rng.normal(0.9, 0.55, n_paths), 0.2, 5.5)

    paper_etf_stress_ret = (
        -2.40 * tips_shock
        - 2.85 * cyber_threat_idx
        - 2.60 * lp_liquidity_crunch
        + rng.normal(0.0, 2.2, n_paths)
    )
    retail_2x_stress_ret = (
        2.0 * paper_etf_stress_ret - 3.80 * lp_liquidity_crunch + rng.normal(0.0, 2.5, n_paths)
    )
    barbell_stress_ret = (
        -0.95 * tips_shock
        + 0.45 * cyber_threat_idx
        - 0.40 * lp_liquidity_crunch
        + 2.35 * phys_supply_bottleneck
        + 1.65
        + rng.normal(0.0, 1.5, n_paths)
    )
    barbell_outperf_pctp = barbell_stress_ret - paper_etf_stress_ret

    return pd.DataFrame(
        {
            "path_id": np.arange(1, n_paths + 1),
            "tips_shock": tips_shock,
            "cyber_threat_idx": cyber_threat_idx,
            "lp_liquidity_crunch": lp_liquidity_crunch,
            "phys_supply_bottleneck": phys_supply_bottleneck,
            "paper_etf_stress_ret": paper_etf_stress_ret,
            "retail_2x_stress_ret": retail_2x_stress_ret,
            "barbell_stress_ret": barbell_stress_ret,
            "barbell_outperf_pctp": barbell_outperf_pctp,
        }
    )
