# Investment Report Fine-Tuning

한국어 금융 특화 LLM 파인튜닝 및 투자 리포트 자동 생성 프로젝트.

## 개요

- **목적**: Qwen2.5 기반 한국어 금융 LLM을 LoRA로 파인튜닝하여 투자 리포트 자동 생성
- **데이터셋**: 68,968개 금융 샘플 (80/10/10 split)
- **모델**: Qwen2.5 (1.5B) + LoRA 4비트 양자화 (unsloth)
- **추론**: Ollama / pi.dev 로컬 서빙

## 주요 컴포넌트

### 데이터 파이프라인 (`src/data_pipeline/`)
- `StockData` — 일별 OHLCV 데이터 모델
- `TechnicalIndicator` — 기술적 지표 데이터 모델
- Parquet/DB 기반 저장소

### 기술적 분석 엔진 (`src/technical_engine/`)
- MA5/20/60, MACD, RSI(14), 볼린저 밴드(20,2), ATR(14)
- TA-Lib 기반 (pure Python fallback 내장)
- 추세 분류 (상승/하락/횡보) + 트레이딩 시그널 (buy/sell/hold)

### 재료 분석 엔진 (`src/narrative_engine/`)
- 뉴스/공시 텍스트 → 재료 분류 (EVENT/SUSTAIN/EXIT)
- 감성 분석 (긍정/부정/중립)

### 리포트 생성기 (`src/report_generator/`)
- 재료 분석 + 기술적 분석 통합 리포트
- Markdown 출력

### 파인튜닝 (`src/finetuning/`)
- Qwen2.5 + LoRA 4비트 양자화
- unsloth 최적화 트레이닝
- Ollama GGUF 변환

## 설치

```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```

## 설정

```bash
copy .env.example .env
```

## 테스트

```bash
pytest tests/ -v
```

## 프로젝트 구조

```
📦 finetune
 ┣ 📂 src/
 ┃ ┣ 📂 data_pipeline/    # 데이터 파이프라인
 ┃ ┣ 📂 technical_engine/ # 기술적 분석 (TA-Lib)
 ┃ ┣ 📂 narrative_engine/ # 재료 분석 (BERT)
 ┃ ┣ 📂 report_generator/ # 리포트 생성
 ┃ ┗ 📂 finetuning/       # LoRA 파인튜닝
 ┣ 📂 tests/
 ┣ 📂 data/
 ┣ 📜 requirements.txt
 ┣ 📜 config.yaml
 ┗ 📜 .env.example
```

## 라이선스

MIT
