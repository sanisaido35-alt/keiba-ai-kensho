"""lin04place: 複勝に入るかどうかを当てるモデル（2026-12-08、相談/012 第2章の仕様）。
lin04all と同じ作り方（同じ89特徴量、段ごとの点の足し算、段の区切りは毎年その年より前のデータで作り直す、
月ごとにその月より前のデータだけで学習）。変えるのは目的だけ:
  1着を当てる → 「複勝の払戻がある着順に入るか（1/0）」を当てる（1頭ごとの二値の対数尤度）。
  出走が8頭以上なら3着以内、5〜7頭なら2着以内。5頭未満は複勝の発売がないので学習にも評価にも使わない。
  出走頭数 = そのレースのデータの行数（データには出走した馬＝完走・中止だけが入っている。取消・除外は入っていない）。
オッズ・人気は使わない（2005年以前は単勝オッズがデータにないので、オッズの有無で行を絞ってはいけない）。ランダムな部分はない。
出力: data/兵庫全/<名前>_place.pkl … 馬ごとの見込み p_place（race_id, umaban, date, 着順, 単勝オッズ, 出走頭数, k, y_place）
使い方: python scripts/lin_place.py [--name lin04place] [--l2 0.001]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

os.environ.setdefault("KEIBA_REGION", "兵庫全")
os.environ.setdefault("KEIBA_TRAIN_START", "1998-01-01")
os.environ.setdefault("LIN_START", "2006-01-01")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import region  # noqa: E402
from lin_bins import START, encode, make_bins  # noqa: E402
from linear_model import load  # noqa: E402


def nll(wb, X, y, l2, nr):
    """二値の対数尤度（切片つき。切片には罰を掛けない）。lin04all と同じく「レース数あたり」で罰の強さをそろえる。"""
    w, b = wb[:-1], wb[-1]
    s = X @ w + b
    loss = (np.logaddexp(0, s) - y * s).sum()
    g = 1 / (1 + np.exp(-s)) - y
    return (loss + l2 * nr * 0.5 * (w @ w)) / nr, np.r_[(X.T @ g + l2 * nr * w) / nr, g.sum() / nr]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lin04place")
    ap.add_argument("--l2", type=float, default=0.001)
    a = ap.parse_args()
    d = load()
    d["n_start"] = d.groupby("race_id")["race_id"].transform("size")
    d = d[d["n_start"] >= 5].reset_index(drop=True)                        # 5頭未満は複勝なし
    d["k"] = np.where(d["n_start"] >= 8, 3, 2)
    fin = np.nan_to_num(d["res_finish"].to_numpy(dtype=float), nan=99)
    d["y_place"] = (fin <= d["k"]).astype(int)
    print(f"{a.name}: {len(d)}行 / {d['race_id'].nunique()}レース / 入った割合 {d['y_place'].mean():.3f} / l2={a.l2}", flush=True)
    months = pd.period_range(START[:7], "2026-10", freq="M")
    dates = d["date"].to_numpy()
    rid = d["race_id"].to_numpy()
    y = d["y_place"].to_numpy(dtype=float)
    outs, t0, bin_year, X, wb = [], time.time(), None, None, None
    for m in months:
        lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
        te_i = np.flatnonzero((dates >= lo) & (dates < hi))
        if len(te_i) == 0:
            continue
        if m.year != bin_year:                                             # その年より前のデータだけで区切りを作り直す
            bin_year = m.year
            X, _ = encode(d, make_bins(d, f"{m.year}-01-01"))
            wb = np.zeros(X.shape[1] + 1)
            print(f"  {m.year}年: 区切りを作り直し → 段 {X.shape[1]}個", flush=True)
        tr_i = np.flatnonzero(dates < lo)
        nr = len(np.unique(rid[tr_i]))
        r = minimize(nll, wb, args=(X[tr_i], y[tr_i], a.l2, nr), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        wb = r.x
        o = d.iloc[te_i][["race_id", "horse_id", "umaban", "date", "res_finish", "res_win_odds", "n_start", "k", "y_place"]].copy()
        o["p_place"] = 1 / (1 + np.exp(-(X[te_i] @ wb[:-1] + wb[-1])))
        outs.append(o)
        print(f"  {m} 学習{nr}レース 収束{'○' if r.success else '×'} {time.time() - t0:.0f}秒", flush=True)
    pd.concat(outs, ignore_index=True).to_pickle(region.DATA / f"{a.name}_place.pkl")
    print(f"→ {a.name} 完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
