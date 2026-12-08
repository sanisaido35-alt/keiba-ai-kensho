"""lgb01: LightGBM でレース単位のランキング学習（2026-12-08、ユーザーの指示＝相談/016）。
材料は lin04all と同じ89特徴量だけ（計算の仕方だけを変えて効果を切り分ける）。オッズ・人気は使わない。
  学習: レースをグループにした LambdaRank。答えは 1着=3、2〜3着=2、それ以外=0。
  月ごとに、その月より前のデータだけ（1998年〜）で学習し直して、その月を予想する（2006-01〜2026-10）。
  ランダムな部分をなくす: 列・行の間引きなし（feature_fraction=1、bagging なし）、deterministic、スレッド数固定、種固定。
  木の本数は固定（結果を見て選ばない）。
  勝率への直し方: 点数をレースの中で exp して合計1に割り振る。点数の強さ（1つの係数）は、
                  「それまでの月の、学習に使っていない予想」の勝ち馬の当てはまりが一番よくなる値を使う（過去だけ）。
                  評価側（lin_search.Track.probs）でも同じく過去の月だけで強さを選び直す。lin04all と同じ通り道。
出力: data/兵庫全/<名前>_contrib.pkl（C は点数1列。muse_compare / muse_blend がそのまま読める）
使い方: python scripts/lgb_walk.py [--name lgb01] [--check 2020-01]   （--check: その月を2回学習して同じ数字になるか確かめるだけ）
"""
import argparse
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

os.environ.setdefault("KEIBA_REGION", "兵庫全")
os.environ.setdefault("KEIBA_TRAIN_START", "1998-01-01")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import region  # noqa: E402
from linear_model import FEATS, Races, load, softmax_in_race  # noqa: E402

START = os.environ.get("LIN_START", "2006-01-01")
PARAMS = {"objective": "lambdarank", "label_gain": [0, 1, 3, 7], "lambdarank_truncation_level": 20,
          "learning_rate": 0.06, "num_leaves": 31, "min_data_in_leaf": 100, "lambda_l2": 1.0,
          "feature_fraction": 1.0, "bagging_fraction": 1.0, "bagging_freq": 0,
          "deterministic": True, "force_row_wise": True, "num_threads": 2, "seed": 0, "verbose": -1}
ROUNDS = 200


def fit_predict(d, y, tr_i, te_i):
    tr = d.iloc[tr_i]
    ds = lgb.Dataset(tr[FEATS], y[tr_i], group=tr.groupby("race_id", sort=False).size().to_numpy())
    return lgb.train(PARAMS, ds, ROUNDS).predict(d.iloc[te_i][FEATS])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lgb01")
    ap.add_argument("--check", default="")
    ap.add_argument("--m008", action="store_true", help="以前の m008_10y と同じ設定にそろえる（学習率0.03・木400本・答えは1着3/2着2/3着1）。"
                    "違いは列・行の間引きをしないことだけ。特徴量は LIN_FEATS、学習の開始日は KEIBA_TRAIN_START、予想の開始月は LIN_START で指定する")
    a = ap.parse_args()
    global ROUNDS
    if a.m008:
        PARAMS.update({"learning_rate": 0.03}); PARAMS.pop("label_gain"); PARAMS.pop("lambdarank_truncation_level"); ROUNDS = 400
    d = load()
    fin = np.nan_to_num(d["res_finish"].to_numpy(dtype=float), nan=99)
    y = np.where(fin == 1, 3, np.where(fin <= 3, 2, 0)).astype(int)
    if a.m008:
        y = np.where(fin == 1, 3, np.where(fin == 2, 2, np.where(fin == 3, 1, 0))).astype(int)
    dates = d["date"].to_numpy()
    print(f"{a.name}: {len(FEATS)}特徴量 / {len(d)}行 / 木{ROUNDS}本", flush=True)
    if a.check:
        m = pd.Period(a.check, freq="M"); lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
        tr_i, te_i = np.flatnonzero(dates < lo), np.flatnonzero((dates >= lo) & (dates < hi))
        t0 = time.time(); s1 = fit_predict(d, y, tr_i, te_i); t1 = time.time() - t0; s2 = fit_predict(d, y, tr_i, te_i)
        print(f"{a.check}: 学習{len(tr_i)}行 1回{t1:.0f}秒 / 2回の点数の差の最大 {np.abs(s1 - s2).max()} / 点数の幅 {s1.min():.2f}〜{s1.max():.2f}")
        return
    months = pd.period_range(START[:7], "2026-10", freq="M")
    outs, S, past_s, past_meta, t, t0 = [], [], [], [], 1.0, time.time()
    for m in months:
        lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
        te_i = np.flatnonzero((dates >= lo) & (dates < hi))
        tr_i = np.flatnonzero(dates < lo)
        if len(te_i) == 0 or len(tr_i) == 0:
            continue
        if past_s:                                         # 強さ: それまでの月の「学習に使っていない予想」だけで決める
            ps, pm = np.concatenate(past_s), pd.concat(past_meta)
            R = Races(pm["race_id"], pm["res_finish"]); win = np.nan_to_num(pm["res_finish"].to_numpy(dtype=float), nan=99) == 1
            t = minimize_scalar(lambda k: -np.log(np.clip(softmax_in_race(k * ps, R)[win], 1e-12, 1)).sum(), bounds=(0.05, 5.0), method="bounded").x
        s = fit_predict(d, y, tr_i, te_i)
        te = d.iloc[te_i]
        past_s.append(s); past_meta.append(te[["race_id", "res_finish"]])
        o = te[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win"]].copy()
        o["p"] = softmax_in_race(t * s, Races(te["race_id"], te["res_finish"]))
        outs.append(o); S.append((t * s).astype(np.float32))
        print(f"  {m} 学習{len(tr_i)}行 強さ{t:.2f} {time.time() - t0:.0f}秒", flush=True)
    meta = pd.concat(outs, ignore_index=True)
    pd.to_pickle({"meta": meta, "C": np.concatenate(S)[:, None], "feats": ["lgb_score"]}, region.DATA / f"{a.name}_contrib.pkl")
    print(f"→ {a.name} 完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
