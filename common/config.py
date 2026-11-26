"""프로젝트 공통 설정: 과제 가이드라인의 공통 실험 규칙을 한곳에 모아 둠.

샘플링(sampling/)과 순방향 실험(forward/)이 모두 이 파일을 읽는다.
값을 바꾸면 두 단계가 같은 규칙을 쓰게 되므로, 실험 중간에는 바꾸지 말 것.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ 경로
SAMPLING_DIR = ROOT / "sampling"
TOYLC_IN_DIR = SAMPLING_DIR / "toylc_inputs"     # Toy LC data/ 폴더로 복사할 입력 CSV
TOYLC_OUT_DIR = SAMPLING_DIR / "toylc_outputs"   # Toy LC가 만든 *_calculated.csv 를 여기로 복사
DATASET_DIR = SAMPLING_DIR / "datasets"          # 입력+출력 병합본 (forward 가 읽는 유일한 데이터)
FORWARD_DIR = ROOT / "forward"
RESULTS_DIR = FORWARD_DIR / "results"
LIMITS_FILE = ROOT / "limits.private.json"       # feasibility 기준 (공유 금지, 선택)

# ------------------------------------------------------------------ Toy LC 입출력 규격
ID_COL = "scenario_id"
UNITS = "PCT"
TANK_COLS = [str(i) for i in range(1, 60)]       # 1~4 화물, 5~17 발라스트, 18~59 작은 탱크
CARGO_COLS = [str(i) for i in range(1, 5)]
BALLAST_COLS = [str(i) for i in range(5, 18)]
SUB_COLS = [str(i) for i in range(18, 60)]
OUTPUT_COLS = ["draft", "trim", "heel", "shearforce", "bendingmoment", "propellerimmersion"]
ATTITUDE_COLS = ["draft", "trim", "heel"]
TOYLC_MAX_ROWS = 100_000                          # Toy LC 1회 입력 최대 행 수
ROUND_DECIMALS = 3

# ------------------------------------------------------------------ 가이드라인 2.1 성공 판정 기준
# 테스트 시나리오 1개에서 세 변수를 "동시에" 만족하면 성공 (경계 포함)
SUCCESS_TOL = {"draft": 0.10, "trim": 0.10, "heel": 0.3}   # m, m, deg

# ------------------------------------------------------------------ 가이드라인 2.2 데이터·예산 제한
MAX_TRAIN = 10_000                  # B 주제 학습 데이터 상한 (내부 검증셋 포함)
POOL_SIZE = MAX_TRAIN               # 반복(시드)마다 만드는 학습 풀 크기. 예산 n은 이 풀의 앞 n개
TARGET_SUCCESS = (0.70, 0.80)       # 기준 방법(Random + LightGBM) 목표 성공률
PILOT_GRID = [100, 200, 500, 1000, 2000, 5000, 10000]
BUDGET_MULTIPLIERS = [0.5, 1.0, 2.0]   # 본실험: 0.5N, N, 2N

# ------------------------------------------------------------------ 가이드라인 2.3 반복 실행과 시드
N_SEEDS = 30                        # 본실험 독립 반복 수
N_PILOT_SEEDS = 10                  # 예비실험 반복 수 (10 x 10,000 = Toy LC 1회 분량)
TEST_SIZE = 2_000                   # 공통 테스트셋 크기 (학습·튜닝에 절대 사용 안 함)
INNER_VAL_FRAC = 0.2                # 학습 데이터 안에서 떼는 검증셋 비율 (HP 조정·early stopping)


def pool_seed(design: str, rep: int) -> int:
    """설계별·반복별 난수 시드. 설계마다 구간을 분리해 학습/테스트 데이터가 겹치지 않게 함."""
    base = {"sobol": 10_000, "random": 20_000, "test": 90_000}[design]
    return base + rep


# 데이터셋 이름 = toylc_inputs/<name>*.csv, datasets/<name>.csv
DATASETS = {
    #  name           design    reps            rows/rep    용도
    "pilot_random": ("random", N_PILOT_SEEDS, POOL_SIZE),   # 예비실험 (가이드라인 2.2-1)
    "train_sobol":  ("sobol",  N_SEEDS,       POOL_SIZE),   # 본실험 학습 풀
    "test_random":  ("test",   1,             TEST_SIZE),   # 공통 테스트셋
}
OPS_TEST = "ops_test"   # (선택) 기존 100k 운항 조건 데이터에서 뽑은 분포이동 테스트셋
