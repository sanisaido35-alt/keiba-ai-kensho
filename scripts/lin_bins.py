"""lin03: 重みを足し合わせるモデルで、特徴量ごとの「形」を段ごとに付けられるようにしたもの（2026-11-29）。

言葉の区別（ユーザーと決めた）:
  配分 = その特徴量全体をどれだけ強く効かせるか（配分CSVの「倍率」。手で押し引きする。1特徴量に1つ）
  形   = その特徴量の値ごとに何点付くか（例: 3歳 +0.2、8歳 −0.5）。AIがデータから決める

  点数 = Σ（特徴量の形で決まる点 × 倍率）、勝率 = レースの中で exp(点数) を合計1に割り振ったもの
  形の段: 値の種類が12以下の特徴量はその値ごと、それ以外は10等分（2019-01 より前のデータで区切りを1回だけ決める）。
          値がない（初出走など）は「値なし」の段を別に持つ。
  形は 1〜3着の並びが一番よく当たるように決める。月ごとに、その月より前のデータだけで決め直す（2019-01〜2026-10）。
  ランダムな部分はない。

出力: data/兵庫/lin03_contrib.pkl … 各馬・各特徴量の「形で決まる点」（倍率を掛ける前）。倍率探し（lin_search.py）が使う
      experiments/兵庫/preds/lin03(.pkl/_final.pkl)  … 倍率すべて1のときの予想
      reports/兵庫/lin03_weights.csv               … 特徴量ごとの効き（点のばらつき）と、段ごとの点
使い方: python scripts/lin_bins.py [--l2 0.1] [--name lin03]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar

os.environ.setdefault("KEIBA_REGION", "兵庫")
os.environ.setdefault("KEIBA_TRAIN_START", "2017-11-20")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import region  # noqa: E402
from linear_model import FEATS, PREDS, REP, Races, load, nll, softmax_in_race  # noqa: E402

START = os.environ.get("LIN_START", "2019-01-01")   # 予想を始める月（形の区切りはこれより前のデータで決める）
NBIN = 10


def make_bins(d, cutoff=None):
    """特徴量ごとの区切り。cutoff より前のデータで作る（既定は START。--rebin のときは毎年1月に、その年より前のデータで作り直す）。"""
    base = d[d["date"] < (cutoff or START)]
    bins = {}
    for c in FEATS:
        v = base[c].dropna().to_numpy(dtype=float)
        u = np.unique(v)
        if len(u) <= 12:
            edges = (u[1:] + u[:-1]) / 2 if len(u) > 1 else np.array([])
            labels = [f"{x:g}" for x in u]
        else:
            q = np.unique(np.quantile(v, np.linspace(0, 1, NBIN + 1)[1:-1]))
            edges = q
            lo = np.r_[-np.inf, q]
            hi = np.r_[q, np.inf]
            labels = [f"{a:.3g}〜{b:.3g}" for a, b in zip(lo, hi)]
        bins[c] = (edges, labels + ["値なし"])
    return bins


def encode(d, bins):
    """疎な0/1の表（1行に特徴量の数だけ1が立つ）と、各列がどの特徴量か。"""
    rows, cols, off, owner = [], [], 0, []
    n = len(d)
    ar = np.arange(n)
    for c in FEATS:
        edges, labels = bins[c]
        v = d[c].to_numpy(dtype=float)
        k = np.searchsorted(edges, v, side="right")
        k = np.where(np.isnan(v), len(labels) - 1, k)
        rows.append(ar)
        cols.append(off + k)
        owner += [c] * len(labels)
        off += len(labels)
    X = sparse.csr_matrix((np.ones(n * len(FEATS)), (np.concatenate(rows), np.concatenate(cols))), shape=(n, off))
    return X, np.array(owner)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lin03")
    ap.add_argument("--l2", type=float, default=0.1)
    ap.add_argument("--rebin", action="store_true", help="毎年1月に、その年より前のデータで段の区切りを作り直す（2026-12-07。"
                    "区切りを2006年より前で固定すると、その頃まだ無かった上がり3F系などが「値なし」1段だけになって効かなくなるため）")
    a = ap.parse_args()
    d = load()
    bins = make_bins(d)
    X, owner = encode(d, bins)
    fidx = {c: np.flatnonzero(owner == c) for c in FEATS}
    print(f"{a.name}: {len(FEATS)}特徴量 → 段 {X.shape[1]}個 / {len(d)}行 / l2={a.l2}", flush=True)
    months = pd.period_range(START[:7], "2026-10", freq="M")
    dates = d["date"].to_numpy()
    w = np.zeros(X.shape[1])
    outs, contribs, t0 = [], [], time.time()
    bin_year = None
    for m in months:
        lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
        te_i = np.flatnonzero((dates >= lo) & (dates < hi))
        if len(te_i) == 0:
            continue
        if a.rebin and m.year != bin_year:   # その年より前のデータだけで区切りを作り直す（重みは0からやり直し）
            bin_year = m.year
            bins = make_bins(d, f"{m.year}-01-01")
            X, owner = encode(d, bins)
            fidx = {c: np.flatnonzero(owner == c) for c in FEATS}
            w = np.zeros(X.shape[1])
            print(f"  {m.year}年: 区切りを作り直し → 段 {X.shape[1]}個", flush=True)
        tr_i = np.flatnonzero(dates < lo)
        tr, te = d.iloc[tr_i], d.iloc[te_i]
        Xtr, Xte = X[tr_i], X[te_i]
        Rtr, Rte = Races(tr["race_id"], tr["res_finish"]), Races(te["race_id"], te["res_finish"])
        r = minimize(nll, w, args=(Xtr, Rtr, a.l2), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        w = r.x
        s_tr = Xtr @ w
        win = np.nan_to_num(tr["res_finish"].to_numpy(dtype=float), nan=99) == 1
        f = lambda t: -np.log(np.clip(softmax_in_race(t * s_tr, Rtr)[win], 1e-12, 1)).sum()
        t = minimize_scalar(f, bounds=(0.2, 3.0), method="bounded").x
        # 特徴量ごとの「形で決まる点」（強さ t を掛けた後、倍率を掛ける前）
        C = np.column_stack([t * (Xte[:, fidx[c]] @ w[fidx[c]]) for c in FEATS]).astype(np.float32)
        contribs.append(C)
        o = te[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win"]].copy()
        o["p"] = softmax_in_race(C.sum(axis=1).astype(float), Rte)
        outs.append(o)
        print(f"  {m} 学習{len(Rtr.start)}レース 収束{'○' if r.success else '×'} 強さ{t:.2f} {time.time() - t0:.0f}秒", flush=True)
    meta = pd.concat(outs, ignore_index=True)
    C = np.vstack(contribs)
    pd.to_pickle({"meta": meta, "C": C, "feats": FEATS}, region.DATA / f"{a.name}_contrib.pkl")
    p = meta.dropna(subset=["res_win_odds"])
    p = p[p["res_win_odds"] > 0].copy()
    p["p_mkt"] = (1 / p["res_win_odds"]) / (1 / p["res_win_odds"]).groupby(p["race_id"]).transform("sum")
    p["p_raw"] = p["p_blend"] = p["p"]
    PREDS.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    p[p["date"] < config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{a.name}.pkl")
    p[p["date"] >= config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{a.name}_final.pkl")
    # 特徴量ごとの効き（点のばらつき）と、最後の月の段ごとの点
    try:
        from make_haibun_table import DESC
    except Exception:
        DESC = {}
    sd = C.std(axis=0)
    rows = []
    for j, c in enumerate(FEATS):
        pts = w[fidx[c]] - w[fidx[c]].mean()
        rows.append({"特徴量": c, "説明": DESC.get(c, ""), "効き（点のばらつき）": round(float(sd[j]), 4),
                     "配分%": round(100 * float(sd[j] / sd.sum()), 2),
                     "形（段ごとの点）": " / ".join(f"{lab}:{v:+.2f}" for lab, v in zip(bins[c][1], pts)),
                     "倍率": 1.0})
    pd.DataFrame(rows).sort_values("配分%", ascending=False).to_csv(REP / f"{a.name}_weights.csv", index=False, encoding="utf-8-sig")
    print(f"→ {a.name} 完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
