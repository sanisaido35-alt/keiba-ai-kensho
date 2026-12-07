"""重みを足し合わせるモデル（2026-11-29 ユーザー依頼「重みを足し合わせるモデルにしてほしい。配分をCSVに手で書きたい」）。

  点数 = Σ（列の値 × 重み × 倍率）       列の値は、学習期間の平均0・ばらつき1にそろえたもの（空欄は0＝平均）
  勝率 = レースの中で exp(点数) を合計1に割り振ったもの
  重み = 1〜3着の並びが一番よく当たるように決める（1着を当てる → 残りから2着 → 残りから3着。オッズ・人気は使わない）
  倍率 = 配分CSVの「倍率」列（手で書く。1.0=そのまま、0.5=半分、2=倍、0=使わない）。重みを決めた後に掛ける

  - ランダムな部分はない。何回回しても同じ。
  - 月ごとに、その月より前のデータだけで重みを決め直して、その月を予想する（2019-01〜2026-10）。
  - 最後に1つだけ「強さ」をそろえる（学習期間の1着だけで当てはまりが一番よくなる倍率を全体に掛ける）。これも月ごと・過去だけ。
  - レース全体で同じ値の列（頭数・距離など）は、レースの中で比べると打ち消し合うので、重みは0のまま（効かない）。

使い方: set KEIBA_REGION=兵庫 && python scripts/linear_model.py lin01 [--haibun 配分CSV] [--drop 列,列]
出力: experiments/兵庫/preds/<名前>.pkl と <名前>_final.pkl（m019_summary.load / elim_eval で読める形）
      reports/兵庫/<名前>_weights.csv（列ごとの重み。ここに倍率を書けば次の配分CSVになる）
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

os.environ.setdefault("KEIBA_REGION", "兵庫")
os.environ.setdefault("KEIBA_TRAIN_START", "2017-11-20")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import region  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REG = os.environ["KEIBA_REGION"]
PREDS = ROOT / "experiments" / REG / "preds"
REP = ROOT / "reports" / REG
FEATS = json.loads(Path(os.environ.get("LIN_FEATS", ROOT / "reports" / "兵庫" / "m026_features.json")).read_text(encoding="utf-8"))   # LIN_FEATS で特徴量の一覧を差し替えられる（2026-12-08）
START, END = "2019-01-01", "2026-11-01"
L2 = 1.0          # 重みを大きくしすぎない強さ（レース数あたり。小さめ）
STAGE_W = [1.0, 1.0, 1.0]   # 1着・2着・3着の当てはまりの重み


def load():
    d = pd.read_pickle(region.DATA / os.environ.get("LIN_DATASET", "dataset.pkl"))
    d = d[d["date"] >= config.TRAIN_START].copy()
    d = d.sort_values(["race_id", "umaban"]).reset_index(drop=True)
    d["y_win"] = (d["res_finish"] == 1).astype(int)
    return d


class Races:
    """レースごとにまとまった行（race_id で並べてある前提）。"""

    def __init__(self, rid, fin):
        rid = np.asarray(rid)
        self.start = np.r_[0, np.flatnonzero(rid[1:] != rid[:-1]) + 1]
        self.n = len(rid)
        self.gid = np.repeat(np.arange(len(self.start)), np.diff(np.r_[self.start, self.n]))
        fin = np.nan_to_num(np.asarray(fin, dtype=float), nan=99)
        self.stages = []
        for j in (1, 2, 3):
            elig = fin >= j
            chosen = fin == j
            has = np.bincount(self.gid, weights=chosen, minlength=len(self.start)) == 1   # その着順の馬がちょうど1頭いるレースだけ
            self.stages.append((elig & has[self.gid], chosen & has[self.gid], has))

    def gsum(self, v):
        return np.add.reduceat(v, self.start)


def nll(w, X, R, l2):
    s = X @ w
    loss, grad = 0.0, np.zeros_like(w)
    for (elig, chosen, has), sw in zip(R.stages, STAGE_W):
        m = np.where(elig, s, -np.inf)
        mx = np.maximum.reduceat(np.where(elig, s, -1e300), R.start)
        e = np.where(elig, np.exp(m - mx[R.gid]), 0.0)
        z = R.gsum(e)
        lz = np.where(has, np.log(np.where(has, z, 1.0)) + mx, 0.0)
        loss -= sw * (R.gsum(np.where(chosen, s, 0.0)).sum() - lz.sum())
        pi = np.where(elig, e / np.where(z > 0, z, 1.0)[R.gid], 0.0)
        grad -= sw * (X.T @ (chosen.astype(float) - pi))
    nr = len(R.start)
    return (loss + l2 * nr * 0.5 * (w @ w)) / nr, (grad + l2 * nr * w) / nr


def softmax_in_race(s, R):
    mx = np.maximum.reduceat(s, R.start)
    e = np.exp(s - mx[R.gid])
    return e / R.gsum(e)[R.gid]


def standardize(tr, te, cols):
    mu = tr[cols].mean()
    sd = tr[cols].std().replace(0, 1).fillna(1)
    f = lambda x: ((x[cols] - mu) / sd).clip(-5, 5).fillna(0).to_numpy(dtype=float)
    return f(tr), f(te), sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--haibun", default="")
    ap.add_argument("--drop", default="")
    a = ap.parse_args()
    cols = [c for c in FEATS if c not in set(filter(None, a.drop.split(",")))]
    mult = pd.Series(1.0, index=cols)
    if a.haibun:
        h = pd.read_csv(a.haibun, encoding="utf-8-sig").set_index("特徴量")["倍率"]
        mult.update(h[h.index.isin(cols)].astype(float))
    d = load()
    print(f"{a.name}: {len(cols)}列 / 倍率が1以外 {int((mult != 1).sum())}列 / {len(d)}行", flush=True)
    months = pd.period_range(START[:7], "2026-10", freq="M")
    outs, ws, w = [], [], np.zeros(len(cols))
    t0 = time.time()
    for m in months:
        lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
        te = d[(d["date"] >= lo) & (d["date"] < hi)]
        if te.empty:
            continue
        tr = d[d["date"] < lo]
        Xtr, Xte, sd = standardize(tr, te, cols)
        Rtr, Rte = Races(tr["race_id"], tr["res_finish"]), Races(te["race_id"], te["res_finish"])
        r = minimize(nll, w, args=(Xtr, Rtr, L2), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        w = r.x
        wm = w * mult.to_numpy()
        # 強さをそろえる（学習期間の1着だけで）
        s_tr = Xtr @ wm
        win = np.nan_to_num(tr["res_finish"].to_numpy(dtype=float), nan=99) == 1
        f = lambda t: -np.log(np.clip(softmax_in_race(t * s_tr, Rtr)[win], 1e-12, 1)).sum()
        t = minimize_scalar(f, bounds=(0.2, 3.0), method="bounded").x
        o = te[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win"]].copy()
        o["p_raw"] = softmax_in_race(Xte @ wm, Rte)
        o["p"] = softmax_in_race(t * (Xte @ wm), Rte)
        outs.append(o)
        ws.append(pd.Series(w / sd.to_numpy(), index=cols, name=str(m)).to_frame().T.assign(_強さ=t, _重み=[w.tolist()]))
        print(f"  {m} 学習{len(Rtr.start)}レース 収束{'○' if r.success else '×'} 強さ{t:.2f} {time.time() - t0:.0f}秒", flush=True)
    p = pd.concat(outs, ignore_index=True).dropna(subset=["res_win_odds"])
    p = p[p["res_win_odds"] > 0]
    p["p_mkt"] = (1 / p["res_win_odds"]) / (1 / p["res_win_odds"]).groupby(p["race_id"]).transform("sum")
    p["p_blend"] = p["p"]
    PREDS.mkdir(parents=True, exist_ok=True)
    p[p["date"] < config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{a.name}.pkl")
    p[p["date"] >= config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{a.name}_final.pkl")
    # 重みの表（最後の月の重み、平均0・ばらつき1にそろえた列1つ分あたり）
    last = np.array(ws[-1]["_重み"].iloc[0])
    allw = np.array([x["_重み"].iloc[0] for x in ws])
    desc = {}
    try:
        from make_haibun_table import DESC as desc   # noqa: N811
    except Exception:
        pass
    tab = pd.DataFrame({"特徴量": cols, "説明": [desc.get(c, "") for c in cols],
                        "重み": last.round(4), "重みの向き": np.where(last >= 0, "大きいほど強い", "小さいほど強い"),
                        "配分%": (100 * np.abs(last) / np.abs(last).sum()).round(2),
                        "重みのぶれ(月ごと)": allw.std(axis=0).round(4),
                        "倍率": mult.to_numpy()})
    tab.loc[np.abs(last) < 1e-9, "重みの向き"] = "効かない（レース全体で同じ値など）"
    tab = tab.sort_values("配分%", ascending=False)
    REP.mkdir(parents=True, exist_ok=True)
    tab.to_csv(REP / f"{a.name}_weights.csv", index=False, encoding="utf-8-sig")
    print(f"→ {PREDS / a.name}.pkl / {REP / a.name}_weights.csv  ({time.time() - t0:.0f}秒)")


if __name__ == "__main__":
    main()
