# 발라스트 순방향 대리모델 비교 실험

59개 탱크 적재율(%)을 입력으로 Toy LC 출력 6개(draft, trim, heel, shearforce, bendingmoment, propellerimmersion)를
예측하는 순방향 모델들을 같은 조건에서 비교하는 코드입니다.
학부연구생 과제 가이드라인의 주제 B(순방향 모델 성능 비교) 규칙에 맞춰 만들었습니다.

비교 모델: LightGBM(기준선), Ridge, Lasso, MLP, GPR, SVR, Stacking (+ 선택: Random Forest)

## 폴더 구조

```
ballast-forward/
├── common/
│   ├── config.py          공통 설정 (성공 기준, 데이터 상한, 시드, 경로)
│   └── io.py              Toy LC CSV 읽기/쓰기/검증
├── sampling/              데이터 만들기
│   ├── samplers.py        random / scrambled Sobol 샘플러
│   ├── make_inputs.py     Toy LC 입력 CSV 생성
│   ├── collect.py         Toy LC 결과 병합
│   ├── make_ops_testset.py  (선택) 운항 조건 테스트셋 생성
│   ├── toylc_inputs/      Toy LC 입력 CSV
│   ├── toylc_outputs/     Toy LC 결과 CSV
│   └── datasets/          병합된 데이터 (forward 가 읽는 곳)
├── forward/               모델 비교
│   ├── models.py          모델 정의와 하이퍼파라미터
│   ├── core.py            데이터 선택, 지표, 실행 기록
│   ├── pilot.py           예비실험 (예산 N 결정)
│   ├── run.py             본실험
│   ├── figures.py         그림, 표
│   └── results/           실험 결과 (budget.json 만 포함)
├── reference/             제가 돌린 결과 (비교용)
└── limits.example.json    limits.private.json 형식 예시
```

## 1. 환경 설정

Python 3.10 이상에서 확인했습니다.

```bash
git clone <저장소 주소> ballast-forward
cd ballast-forward
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

모든 명령은 저장소 루트에서 `python -m ...` 형태로 실행합니다.

## 2. 데이터 준비

데이터 CSV는 용량 때문에 저장소에 넣지 않았습니다 (`train_sobol.csv` 하나가 140 MB 정도).
둘 중 하나로 준비하면 됩니다.

### 방법 A. 전달받은 데이터 사용

`ballast_datasets.zip` 을 저장소 루트에서 풀면 `sampling/datasets/` 에 아래 파일이 들어갑니다.

| 파일 | 내용 |
|---|---|
| `train_sobol.csv` | 본실험 학습 풀. scrambled Sobol, 30 반복 x 10,000개 |
| `pilot_random.csv` | 예비실험용. 균등 랜덤, 10 반복 x 10,000개 |
| `test_random.csv` | 공통 테스트셋 2,000개 (학습·튜닝에 사용 안 함) |
| `ops_test.csv` | (선택) 운항 조건 테스트셋 5,000개 (FLD/FLA/BLD/BLA/PRT 각 1,000) |

```bash
unzip ballast_datasets.zip -d .
```

같은 폴더의 `*_build.json` 에 각 파일의 md5가 있어서 같은 데이터인지 확인할 수 있습니다.

### 방법 B. Toy LC로 직접 생성 (가지고 계신 데이터 사용)

```bash
python -m sampling.make_inputs      # sampling/toylc_inputs/ 에 입력 CSV 5개 생성
```

`toylc_inputs/` 의 CSV를 하나씩 Toy LC의 `data/` 폴더에 넣고 실행한 뒤,
생성된 `<이름>_calculated.csv` 를 `sampling/toylc_outputs/` 로 복사합니다. 다 되면:

```bash
python -m sampling.collect          # sampling/datasets/ 에 병합본 생성
```

시드가 고정되어 있어서 같은 입력이 만들어집니다 (`toylc_inputs/manifest.json` 의 md5로 확인 가능).
`ops_test.csv` 는 예전 100k 운항 조건 데이터가 있어야 만들 수 있어서, 필요하면 방법 A 파일을 쓰는 게 편합니다.
없어도 본실험은 돌아가고 `ops_*` 지표만 빠집니다.

## 3. limits.private.json (선택)

shear force, bending moment, propeller immersion 기준값 파일입니다. 공유 범위가 제한된 값이라 저장소에는 없고
`.gitignore` 에 들어 있습니다. 따로 받은 파일을 저장소 루트에 두면 됩니다.

```bash
cp <받은 위치>/limits.private.json .
```

형식은 `limits.example.json` 과 같습니다 (`[하한, 상한]`, 없는 쪽은 `null`).
이 파일은 참고 지표(`*_feas_agree`, feasibility 판정 일치율)에만 쓰이고 성공률 계산에는 영향이 없습니다.
없으면 그 열만 빠지고 나머지는 똑같이 돌아갑니다.

## 4. 실행

### 특정 모델만 빠르게 돌려보기 (GPR만)

```bash
python -m forward.run --models gpr --seeds 0-2 --tag gpr_try
python -m forward.figures --tag gpr_try
```

`forward/results/budget.json` 에 제가 정한 예산(N=5000 → 2500, 5000, 10000)이 들어 있어서 예비실험 없이 바로 돌아갑니다.
결과는 `forward/results/gpr_try/` 에 생깁니다.

### 전체 모델 본실험

```bash
python -m forward.run                                          # 기본 7개 모델 x 3 예산 x 30 시드
python -m forward.run --models lightgbm ridge lasso mlp svr stacking   # 빠른 모델 먼저
python -m forward.run --models gpr                             # GPR 따로
python -m forward.figures                                      # 그림·표 (tag=main)
```

- 결과가 한 줄씩 바로 `results/<tag>/runs.csv` 에 저장되고, 다시 실행하면 끝난 조합은 건너뜁니다. 중간에 멈춰도 됩니다.
- 설정을 바꿔서 돌릴 때는 `--tag` 를 새로 주면 결과 폴더가 분리됩니다.

### 주요 옵션 (`forward.run`)

| 옵션 | 설명 |
|---|---|
| `--models gpr svr ...` | 돌릴 모델 (`lightgbm ridge lasso mlp gpr svr stacking rf`) |
| `--seeds 0-4` / `--seeds 0,3,7` | 시드(반복) 지정, 기본 0-29 |
| `--N 3000` | 예산 N 직접 지정 → 0.5N, N, 2N |
| `--budgets 1000 4000` | 예산 목록 직접 지정 |
| `--fixed-data` | 모든 시드가 같은 학습 데이터(반복 0)를 쓰고 시드는 모델 난수에만 사용 |
| `--tag 이름` | 결과 폴더 이름 (기본 `main`) |
| `--n-jobs 4` | 병렬 작업 수 (기본 -1 = 전체 코어) |

`forward.figures` 는 `--tag`, `--seed`(산점도에 쓸 시드) 옵션이 있습니다.

### 예비실험 (예산 N 다시 정하기)

```bash
python -m forward.pilot
```

Random + LightGBM으로 n = 100 ~ 10,000 에서 성공률을 재고 `results/budget.json` 을 덮어씁니다.
제 결과로는 2N ≤ 10,000 안에서 LightGBM이 70~80%에 도달하지 못해 N=5000으로 정했습니다 (`in_target: false`).

## 5. 결과 파일

`forward/results/<tag>/` 아래에 생깁니다.

| 파일 | 내용 |
|---|---|
| `runs.csv` | 원자료. 1행 = 모델 x 예산 x 시드 |
| `summary.csv`, `table_n*.md` | 평균 ± 표준편차 표 |
| `fig_parity_n*.png` | 예측 vs Toy LC 산점도 (Trim, Heel, Draft) |
| `fig_success_box.png` | 시드별 성공률 박스플롯 |
| `fig_time_vs_rmse.png` | 단건 추론 시간 대비 RMSE |
| `fig_success_vs_budget.png`, `fig_success_by_var_n*.png` | 예산별, 변수별 성공률 |
| `fig_ops_vs_test.png` | 균등 테스트 vs 운항 조건 테스트 (ops_test 있을 때) |
| `preds/<model>/*.npy` | 테스트 예측값 (그림 다시 그릴 때 사용) |
| `run_config.json` | 데이터셋, 예산, 하이퍼파라미터, 환경 |

`runs.csv` 주요 열: `test_success`(세 변수 동시 성공), `test_success_{draft,trim,heel}`, `test_{mae,rmse,maxerr}_<출력>`,
`fit_s`(학습 시간), `single_ms`(1건 추론), `batch1k_ms`(1,000건 추론), `model_kb`, `n_params`.

성공 기준은 `common/config.py` 의 `SUCCESS_TOL` (Draft ±0.10 m, Trim ±0.10 m, Heel ±0.3°, 동시 만족)입니다.

## 6. GPR 설정과 소요 시간

GPR은 출력마다 따로 학습하고, 커널은 `ConstantKernel * RBF(ARD, 59개 length scale) + WhiteKernel` 입니다.
n=10,000에서 커널 하이퍼파라미터를 전체 데이터로 최적화하면 너무 오래 걸려서,
학습 데이터 중 500개(`models.GPR_OPT_SUBSET`)로 하이퍼파라미터를 먼저 찾고 그 커널을 고정해 전체 데이터에 적합합니다.
테스트셋은 튜닝에 쓰지 않습니다.

M1 MacBook Air 기준 시드 1회 학습 시간 (출력 6개 합계):

| 모델 | n=2500 | n=5000 | n=10000 |
|---|---|---|---|
| GPR | 약 125초 | 약 145초 | 약 185초 |
| LightGBM | 약 50초 | 약 70초 | 약 100초 |
| Stacking | 약 20초 | 약 30초 | 약 90초 |
| SVR | 2초 | 7초 | 35초 |
| Ridge, Lasso, MLP | 10초 이내 | | |

GPR만 30 시드 x 3 예산을 돌리면 4시간 안팎 걸렸습니다. n=10,000에서는 커널 행렬만 0.8 GB 정도라 메모리 여유가 있는 게 좋습니다.
`GPR_OPT_SUBSET` 을 키우면 정확도가 오를 수 있지만 시간이 세제곱으로 늘어납니다.

같은 비교 안에서는 설정이 모든 시드·모델에 똑같이 적용돼야 하므로,
`common/config.py` 나 `forward/models.py` 를 바꿨다면 새 `--tag` 로 처음부터 다시 돌리는 게 맞습니다.

## 참고 결과 (n=5000, 30 시드 평균)

| 모델 | 성공률 (%) | Trim RMSE | Heel RMSE |
|---|---|---|---|
| GPR | 78.6 ± 0.8 | 0.068 | 0.211 |
| Stacking | 26.0 ± 0.9 | 0.178 | 0.516 |
| Ridge | 19.5 ± 0.3 | 0.198 | 0.699 |
| Lasso | 19.5 ± 0.3 | 0.198 | 0.700 |
| SVR | 10.8 ± 0.6 | 0.311 | 0.820 |
| MLP | 6.8 ± 1.0 | 0.232 | 0.891 |
| LightGBM | 3.4 ± 0.5 | 0.353 | 0.886 |

전체 표는 `reference/` 에 있습니다.
