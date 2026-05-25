# 삼성전자 투자 리포트 생성기 (Samsung Stock Report Generator)

삼성전자 (005930) 의 실시간 주가 데이터를 기반으로 투자 리포트를 생성하는 프로젝트입니다. 기술적 분석 지표를 자동 계산하고, HTML 기반의 시각화 리포트를 제공합니다. Qwen2.5 기반의 한국어 금융 특화 LLM 파인튜닝 파이프라인도 포함되어 있습니다.

## 1. 프로젝트 소개

- 삼성전자 (005930) 의 실시간 주가 데이터를 기반으로 투자 리포트를 생성하는 프로젝트
- 기술적 분석 (이동평균선, MACD, RSI, 볼린저밴드, ATR) 자동 계산
- HTML 기반 시각화 리포트 제공 (Canvas 차트, 뉴스페이퍼 레이아웃)
- Qwen2.5 + LoRA/Unsloth 기반 한국어 금융 특화 LLM 파인튜닝 파이프라인 포함

## 2. 주요 기능

### 데이터 수집

yfinance API 를 통한 한국 주식 실시간 OHLCV 데이터 조회. 기업 재무 정보 (시가총액, PER, EPS, 배당수익률 등) 를 수집합니다.

### 기술적 분석 (Technical Analysis Engine)

이동평균선: MA5, MA20, MA60 으로 추세 방향 분류.

MACD (12, 26, 9): 시그널 교차 분석.

RSI(14): 과매수/과매도 판단.

볼린저 밴드(20, 2): 변동성 분석.

ATR(14): 평균 진폭 측정.

추세 방향 판단 (상승/하락/횡보) 및 트레이딩 시그널 (buy/sell/hold) 자동 생성.

### 리포트 생성

Python 스크립트 실행을 통한 실시간 데이터 수집 및 기술적 분석 수행. HTML 리포트 생성 후 Canvas 기반 주가 차트를 렌더링합니다. 외부 라이브러리 없이 순수 JavaScript 로 차트 구현하여 경량화를 실현했습니다.

뉴스페이퍼/매거진 스타일 디자인으로 전문적인 레이아웃을 제공합니다. AI 스타일에서 벗어난 깔끔한 디자인을 유지했습니다.

### LLM 파인튜닝

Qwen2.5 (1.5B) + LoRA 4비트 양자화 파인튜닝을 수행합니다. 68,968 개의 금융 데이터셋 기반 학습을 통해 한국어 금융 문맥에 특화된 모델을 구축합니다. Ollama/pi.dev 연동을 통해 로컬 추론을 지원합니다.

## 3. 시스템 아키텍처

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  yfinance    │───▶│  데이터 처리  │───▶│  기술적 분석  │───▶│  HTML 리포트 │
│  API         │    │  (StockData) │    │  (TA Engine) │    │  생성        │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                                                                    │
                                                                    ▼
                                                           ┌──────────────┐
                                                           │ samsung_     │
                                                           │ report.html  │
                                                           └──────────────┘
```

## 4. 프로젝트 구조

```
📦 kr-stock-report
 ┣ 📂 src/
 ┃ ┣ 📂 data_pipeline/      # 데이터 파이프라인 (OHLCV 모델, 저장, 로드)
 ┃ ┣ 📂 technical_engine/   # 기술적 분석 엔진 (TA-Lib 래퍼)
 ┃ ┣ 📂 narrative_engine/   # 재료 분석 엔진 (뉴스/공시 분석)
 ┃ ┣ 📂 report_generator/   # 리포트 생성 엔진
 ┃ ┗ 📂 finetuning/         # LoRA 파인튜닝 스크립트
 ┣ 📂 tests/                # 테스트 코드 (50 개 전체 통과)
 ┣ 📂 data/                 # 데이터 저장소 (parquet, DB, 리포트)
 ┣ 📜 generate_samsung_report.py  # 삼성전자 리포트 생성 스크립트
 ┣ 📜 requirements.txt      # Python 의존성
 ┣ 📜 config.yaml           # 설정 파일
 ┣ 📜 README.md             # (지금 이 파일)
 ┗ 📜 .gitignore
```

## 5. 설치 방법

```bash
# 1. 저장소 클론
git clone https://github.com/bucheoncityboy/kr-stock-report.git
cd kr-stock-report

# 2. 가상환경 생성 및 활성화
python -m venv venv
.\venv\Scripts\activate   # Windows
source venv/bin/activate   # Linux/Mac

# 3. 의존성 설치
pip install -r requirements.txt
pip install yfinance  # 추가 설치

# 4. 환경 변수 설정 (선택사항)
copy .env.example .env   # Windows
cp .env.example .env      # Linux/Mac
```

## 6. 사용 방법

### 삼성전자 리포트 생성

```bash
python generate_samsung_report.py
```

실행 후 samsung_report.html 파일이 생성됩니다. 브라우저에서 열면 실시간 데이터 기반 리포트를 볼 수 있습니다.

### 리포트 커스터마이징

다른 종목을 분석하려면 generate_samsung_report.py 내의 티커를 변경하세요:

```python
TICKER = "005930.KS"  # 삼성전자
# 다른 종목 예시:
# TICKER = "000660.KS"  # SK하이닉스
# TICKER = "035420.KS"  # NAVER
```

### 테스트 실행

```bash
pytest tests/ -v
# Expected: 50/50 passed
```

## 7. 기술 스택

| 분류 | 기술 |
|------|------|
| 언어 | Python 3.13 |
| 데이터 수집 | yfinance (Yahoo Finance API) |
| 기술적 분석 | TA-Lib / 순수 Python 폴백 |
| 데이터 처리 | pandas, numpy |
| 시각화 | HTML5 Canvas (순수 JavaScript) |
| LLM (파인튜닝) | Qwen2.5, Unsloth, LoRA, bitsandbytes |
| 추론 | Ollama, pi.dev |

## 8. 데이터 모델

### StockData

일별 OHLCV 데이터 구조입니다.

- name: 종목명
- date: 날짜
- open: 시가
- high: 고가
- low: 저가
- close: 종가
- volume: 거래량
- foreign_ratio: 외국인의 비율
- change_pct: 등락률
- trade_amount: 체결금액

### TechnicalIndicator

기술적 지표 구조입니다.

- ma5: 5 일 이동평균선
- ma20: 20 일 이동평균선
- ma60: 60 일 이동평균선
- macd: MACD 지표
- rsi: RSI 지표
- bollinger: 볼린저 밴드
- atr: ATR 지표

### TechnicalAnalysisEngine

지표 계산, 추세 분석, 시그널 생성을 담당합니다.

## 9. 라이선스

MIT License

Copyright (c) 2026 bucheoncityboy
