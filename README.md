# ai-cyber-gold-decoupling-barbell-quant

2005~2026년(22년, 5,726영업일) 장기 패널 데이터 및 2,000경로 몬테카를로 시뮬레이션을 통해 **「AI 해킹 공포가 촉발한 '실물 금' 회귀: 디지털 신뢰 균열과 금 ETF vs 실물 자산 디커플링 심층 진단 및 바벨 헤지 전략」** 원문의 18대 핵심 명제(`C01`~`C18`)를 Python과 R로 전수 교차 검증하는 저장소입니다.

## 주요 검증 범위 (18대 명제 전수 감사)

- **매크로 패러다임 전이 (`C01`~`C03`)**: 평시 TIPS 실질금리·DXY 역상관, 평시 $\Pi_{\text{사이버}} \approx 0$ 수렴 vs 임계치($Z > 1.65$) 돌파 시 비선형 전이 및 디지털 운영 할인율($\Delta_{\text{cyber}}$) 검증
- **시장 미시구조 3단계 붕괴 및 $H_0$ 기각 (`C04`~`C09`)**: 6단계 중개 체인 장애 확률, 평시 AP 차익거래 괴리율 0 수렴, LP/AP 호가 철수, 장부상 금 투매(NAV 할인), 실물 공급 병목(Physical Squeeze), 가격 이원화 및 $H_0$ 기각 검증
- **글로벌 수급 이원화 (`C10`~`C12`)**: 중앙은행·국부펀드 금 본국 송환, 기관 할당 계좌(Allocated Account) 방어 우위, 기관(실물 점유) vs 개인(ETF·2x 레버리지) 비대칭 수급 불균형 및 환금성 제약 검증
- **실전 3축 바벨 모델 & 교차검증 (`C13`~`C18`)**: 실물 100% 단기 리밸런싱 비효율성, 1축(전술 매크로·KRX 금현물), 2축(실물 코어 15% 비용 장기 상각), 3축(현금 20% 버퍼 강제청산 방지·괴리 정상화 저가매수 알파), 22년 장기 백테스트 및 2,000경로 Python-R 독립 교차검증

## 실행 방법

```bash
pip install -r requirements.txt
python -m src.pipeline_workflow --output-dir outputs
Rscript r_analytics/gold_barbell_cross_validation.R outputs/mc_gold_cyber_stress_paths.csv outputs/gold_barbell_r_summary.txt
python -m src.pipeline_workflow --output-dir outputs --r-summary outputs/gold_barbell_r_summary.txt
pytest -v
