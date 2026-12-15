from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


def compute_performance_metrics(returns: np.ndarray, rf_annual: float = 0.03) -> Dict[str, float]:
    r = np.asarray(returns, dtype=float)
    cum = np.cumprod(1.0 + r)
    years = len(r) / 252.0
    cagr_pct = (cum[-1] ** (1.0 / years) - 1.0) * 100.0
    ann_vol_pct = np.std(r, ddof=1) * np.sqrt(252.0) * 100.0
    rf_daily = rf_annual / 252.0
    sharpe = (np.mean(r - rf_daily) / np.std(r, ddof=1)) * np.sqrt(252.0)
    running_peak = np.maximum.accumulate(cum)
    drawdown = (cum / running_peak) - 1.0
    mdd_pct = float(np.min(drawdown) * 100.0)
    calmar = (cagr_pct / abs(mdd_pct)) if mdd_pct < 0 else np.nan
    return {
        "cagr_pct": round(float(cagr_pct), 2),
        "annual_vol_pct": round(float(ann_vol_pct), 2),
        "sharpe_ratio": round(float(sharpe), 3),
        "max_drawdown_pct": round(float(mdd_pct), 2),
        "calmar_ratio": round(float(calmar), 3),
    }


def run_barbell_backtest(
    panel: pd.DataFrame, cfg: Dict[str, Any]
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """원문 4장 6대 전략 22년(2005~2026) 백테스트 (.shift(1) 엄격 적용 + 히스테리시스 괴리 포착)."""
    cost = cfg["friction_and_costs"]
    bw = cfg["barbell_weights"]
    rf_annual = float(cfg["macro_and_cyber"]["risk_free_annual"])

    phys_upfront = float(cost["physical_vat_rate"]) + float(cost["physical_spread_rate"])  # 15%
    krx_fee = float(cost["krx_spot_fee_rate"])

    n = len(panel)
    paper_r = panel["paper_etf_ret"].to_numpy()
    phys_r = panel["phys_gold_ret"].to_numpy()
    krx_r = panel["krx_gold_ret"].to_numpy()
    lev2x_r = panel["lev2x_gold_ret"].to_numpy()
    cash_r = panel["cash_ret"].to_numpy()

    # 엄격한 .shift(1) 과거 정보 기반 괴리 정상화 저가매수 히스테리시스 시그널
    prev_discount = panel["delta_cyber_pct"].shift(1).fillna(0.0).to_numpy()
    entry_th = float(bw["dislocation_entry_discount_pct"])
    exit_th = float(bw["dislocation_exit_discount_pct"])
    deploy_w = float(bw["dislocation_deploy_weight"])

    w_dip_etf = np.zeros(n)
    deployed = False
    for t in range(n):
        if not deployed and prev_discount[t] < entry_th:
            deployed = True
        elif deployed and prev_discount[t] > exit_th:
            deployed = False
        w_dip_etf[t] = deploy_w if deployed else 0.0

    # 전략 1: 100% 금 현물 ETF (Buy & Hold)
    s1 = paper_r.copy()

    # 전략 2: 2x 레버리지 금 파생상품 (개인 고배수 수급 편중)
    s2 = lev2x_r.copy()

    # 전략 3: 100% 오프라인 실물 골드바 (단·중기 리밸런싱 -> 15% 마찰비용 누적)
    s3 = phys_r.copy()
    s3[0] -= phys_upfront
    s3[np.arange(126, n, 126)] -= phys_upfront * 0.35

    # 전략 4: 100% 오프라인 실물 골드바 (장기 Buy & Hold -> 15% 초기비용 장기 상각)
    s4 = phys_r.copy()
    s4[0] -= phys_upfront

    # 전략 5: Paper ETF 50% + 실물 코어 50% (현금 버퍼 0% 풀투자)
    s5 = 0.50 * paper_r + 0.50 * phys_r
    s5[0] -= phys_upfront * 0.50

    # 비교 대조군: 정적 바벨 (현금 20% 고정, 괴리 저가매수 미실행)
    w_krx_base = float(bw["tactical_krx_base"])
    w_phys_fix = float(bw["physical_core_fixed"])
    w_cash_base = float(bw["cash_buffer_base"])
    s6_static = w_krx_base * krx_r + w_phys_fix * phys_r + w_cash_base * cash_r
    s6_static[0] -= phys_upfront * w_phys_fix

    # 전략 6: 혜안 3축 바벨 모델 (전술 KRX 45% + 실물 코어 35% + 현금 버퍼 20% 괴리 정상화 저가매수)
    w_cash = 1.0 - w_krx_base - w_phys_fix - w_dip_etf
    dw_dip = np.abs(np.diff(w_dip_etf, prepend=0.0))
    s6 = (
        w_krx_base * krx_r
        + w_dip_etf * paper_r
        + w_phys_fix * phys_r
        + w_cash * cash_r
        - krx_fee * dw_dip
    )
    s6[0] -= phys_upfront * w_phys_fix

    strategies = {
        "1. 100% Paper Gold ETF (Buy & Hold)": s1,
        "2. 2x Leveraged Gold Derivative (Retail)": s2,
        "3. 100% Physical Gold (Active Rebal, High Friction)": s3,
        "4. 100% Physical Gold (Long-Term Buy & Hold)": s4,
        "5. ETF + Physical Core (0% Cash Buffer)": s5,
        "6. Hyean Gold Barbell (45% KRX/ETF + 35% Phys + 20% Cash)": s6,
    }

    rows = []
    returns_df = pd.DataFrame({"date": panel["date"]})
    for name, r_arr in strategies.items():
        m = compute_performance_metrics(r_arr, rf_annual=rf_annual)
        rows.append({"strategy": name, **m})
        returns_df[name] = r_arr

    m_static = compute_performance_metrics(s6_static, rf_annual=rf_annual)
    m_barbell = compute_performance_metrics(s6, rf_annual=rf_annual)
    buffer_diagnostics = {
        "static_barbell_cagr_pct": m_static["cagr_pct"],
        "static_barbell_sharpe": m_static["sharpe_ratio"],
        "dislocation_alpha_bp_yr": round((m_barbell["cagr_pct"] - m_static["cagr_pct"]) * 100.0, 1),
        "dislocation_deploy_days": int((w_dip_etf > 0).sum()),
        # 초기 매수일(0일차) 일시 마찰비용을 제외하고 실제 운용일([1:]) 기준 극단 손실 집계
        "forced_liq_days_2x": int(np.sum(lev2x_r[1:] < -0.05)),
        "forced_liq_days_barbell": int(np.sum(s6[1:] < -0.05)),
    }

    return pd.DataFrame(rows), returns_df, buffer_diagnostics


def build_friction_amortization_table(cfg: Dict[str, Any]) -> pd.DataFrame:
    """실물 골드바 초기 15% 마찰비용의 보유기간별 연환산 '시스템 붕괴 보험료' 상각표 vs KRX 금현물."""
    cost = cfg["friction_and_costs"]
    upfront = float(cost["physical_vat_rate"]) + float(cost["physical_spread_rate"])
    krx_fee = float(cost["krx_spot_fee_rate"])

    rows = []
    for yr in [1, 2, 3, 5, 10, 15, 20]:
        phys_ann_drag_pct = (1.0 - (1.0 - upfront) ** (1.0 / yr)) * 100.0
        krx_ann_drag_pct = (1.0 - (1.0 - krx_fee) ** (1.0 / yr)) * 100.0
        rows.append(
            {
                "holding_years": yr,
                "physical_amortized_cost_pct_yr": round(phys_ann_drag_pct, 2),
                "krx_spot_amortized_cost_pct_yr": round(krx_ann_drag_pct, 3),
                "krx_cost_advantage_pctp_yr": round(phys_ann_drag_pct - krx_ann_drag_pct, 2),
            }
        )
    return pd.DataFrame(rows)
