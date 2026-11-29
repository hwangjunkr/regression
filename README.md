## 사이트

- 회귀분석: https://hwangjunkr.github.io/regression/
- 인공신경망: https://hwangjunkr.github.io/regression/neural-network.html
- AI 대화: https://hwangjunkr.github.io/regression/chat.html

## 파일

| 파일 | 내용 |
|---|---|
| index.html | 회귀분석 페이지 |
| neural-network.html | 인공신경망 결과 페이지 |
| chat.html | AI 대화 페이지 (Gemma 4 26B A4B) |
| worker.js | AI 대화용 중간 서버 (Cloudflare Worker) |
| chat-test.json | AI 대화 정확도 시험 질문 50개와 결과 |
| linear_regression.py | 선형회귀 파이썬 버전 |
| cover.png | 노션 표지 이미지 |

파이썬 버전은 `pip install numpy matplotlib` 후 `python linear_regression.py`로 실행함. CSV를 쓰려면 파일 경로를 뒤에 붙임.

worker.js는 Cloudflare Workers에 올려 둔 코드와 같음. 대시보드에서 Worker를 만들고 이 코드를 넣은 뒤, 변수 이름 `AI`로 Workers AI 연결(binding)을 추가하면 동작함. API 키는 쓰지 않음.

## 데이터 출처

| 데이터 | 점 수 | 출처 |
|---|---|---|
| 자동차 정지거리 (1920년대) | 50 | Ezekiel, M. (1930) Methods of Correlation Analysis, Wiley (R datasets::cars) |
| 수은 증기압 | 19 | McNeil, D. R. (1977) Interactive Data Analysis, Wiley (R datasets::pressure) |
| 미국 인구 (1790~1970) | 19 | 미국 인구조사 (R datasets::uspop) |
| 효소 반응속도 (처리군) | 12 | Treloar, M. A. (1974), R datasets::Puromycin |
| 테다소나무 성장 | 84 | R datasets::Loblolly |
| 차량 중량 대 연비 | 398 | UCI Auto MPG (seaborn-data/mpg.csv) |
