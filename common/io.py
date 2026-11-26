"""Toy LC 입력 CSV 작성·검증, 결과 CSV 읽기, 병합 데이터셋 로드."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_csv(path):
    """Toy LC 결과 CSV에는 BOM이 붙어 있으므로 utf-8-sig 로 읽고 컬럼명 정리."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def validate_toylc_input(df, path=""):
    """Toy LC 입력 규격: 헤더, PCT, 0~100, 빈칸 없음, id 유일, 최대 100,000행, 파일명."""
    checks = [
        (list(df.columns) == [C.ID_COL, "units"] + C.TANK_COLS, "헤더가 scenario_id,units,1..59 와 다릅니다."),
        ((df["units"] == C.UNITS).all(), "units는 PCT여야 합니다."),
        (not df[C.TANK_COLS].isna().any().any(), "빈 칸이 있습니다 (Toy LC는 0으로 처리)."),
        (df[C.TANK_COLS].values.min() >= 0 and df[C.TANK_COLS].values.max() <= 100, "탱크 값은 0~100이어야 합니다."),
        (not df[C.ID_COL].duplicated().any(), "scenario_id가 중복됩니다."),
        (len(df) <= C.TOYLC_MAX_ROWS, f"Toy LC 입력은 최대 {C.TOYLC_MAX_ROWS}행입니다."),
        (not str(path).endswith("_calculated.csv"), "입력 파일명이 _calculated.csv 로 끝나면 안 됩니다."),
    ]
    for ok, msg in checks:
        if not ok:
            raise ValueError(f"{path}: {msg}")


def to_toylc_frame(X, ids):
    """(n, 59) 적재율 배열 -> Toy LC 입력 DataFrame."""
    df = pd.DataFrame(np.round(X, C.ROUND_DECIMALS), columns=C.TANK_COLS)
    df.insert(0, "units", C.UNITS)
    df.insert(0, C.ID_COL, ids)
    return df


def write_chunks(df, name, out_dir=C.TOYLC_IN_DIR):
    """100,000행 제한에 맞춰 나눠 저장. 1개면 <name>.csv, 여러 개면 <name>_part01.csv ..."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_parts = int(np.ceil(len(df) / C.TOYLC_MAX_ROWS))
    paths = []
    for k in range(n_parts):
        part = df.iloc[k * C.TOYLC_MAX_ROWS:(k + 1) * C.TOYLC_MAX_ROWS]
        p = out_dir / (f"{name}.csv" if n_parts == 1 else f"{name}_part{k + 1:02d}.csv")
        validate_toylc_input(part, p)
        part.to_csv(p, index=False)
        paths.append(p)
    return paths


def load_dataset(name):
    """sampling/datasets/<name>.csv (collect.py 결과) 로드."""
    p = C.DATASET_DIR / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"{p} 가 없습니다. README의 샘플링 단계(make_inputs -> Toy LC -> collect)를 먼저 하세요.")
    df = pd.read_csv(p)
    df.columns = [str(c) for c in df.columns]
    return df
