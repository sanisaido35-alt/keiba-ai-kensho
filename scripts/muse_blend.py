"""Museの提案（相談/008 §3）: 最適ブレンド重み w（2026-12-08）。買い方に依存しない「市場との違い」の物差し。
  r = (1−w)×市場勝率 q + w×AI勝率 p。勝ち馬の対数尤度が一番大きくなる w。
  w=0 ならAIは市場に何も足していない。w が0よりはっきり大きければ、AIのズレに使える情報がある。
  (1) 期間ごとの w と95%の幅（尤度が最大から1.92下がるまでの範囲）
  (2) 人気帯ごとに別の w（1〜3番人気 / 4〜6 / 7以下。馬ごとにその帯の w を使い、レースの中で合計1に直す）
  (3) 月ごとに過去の月だけで w を決めて翌月に使ったときの、市場からの対数尤度の改善
これは「市場と比べる物差し」で、オッズを使う。AIの勝率そのものにはオッズを使っていない。
使い方: python scripts/muse_blend.py lin04all [ほかのモデル…] [出力.csv]
"""
import os, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全"); os.environ.setdefault("LIN_EVAL_START", "2006-01-01")
sys.path.insert(0, "scripts"); import region
from lin_search import Track
PER = [("2006〜2012", "2006", "2012"), ("2013〜2018", "2013", "2018"), ("2019〜2022", "2019", "2022"), ("2023〜2026", "2023", "2026"), ("全部", "2006", "2026")]
W = np.round(np.arange(0, 1.0001, 0.01), 2)


def ll_curve(p, q, win):          # 勝ち馬だけ見ればよい（r はレース内で合計1のまま）
    return np.array([np.log((1 - w) * q[win] + w * p[win]).sum() for w in W])


def best_ci(c):
    k = c.argmax(); ok = np.flatnonzero(c >= c[k] - 1.92)
    return W[k], W[ok.min()], W[ok.max()]


rows = []
for name in [x for x in sys.argv[1:] if not x.endswith(".csv")]:
    z = pd.read_pickle(region.DATA / f"{name}_contrib.pkl"); meta, C = z["meta"], z["C"].astype(float)
    ok = (meta["res_win_odds"] > 0).to_numpy(); meta, C = meta[ok].reset_index(drop=True), C[ok]
    m = (meta["race_id"].astype(str).str[4:6] == "50").to_numpy(); tr = Track(meta[m], C[m])   # 園田
    p, q = tr.probs(tr.C @ np.ones(C.shape[1])), tr.q
    yr = tr.meta["date"].astype(str).str[:4].to_numpy(); mon = tr.meta["date"].astype(str).str[:7].to_numpy()
    win = (tr.y == 1) & tr.evalrow
    rank = pd.Series(tr.odds).groupby(tr.gid).rank(method="first").to_numpy()
    band = np.where(rank <= 3, 0, np.where(rank <= 6, 1, 2))
    # (3) 月ごとに過去だけで w を決める
    months = np.unique(mon[win]); cur = np.zeros(len(W)); wf_gain = {}; wf_w = {}
    for mo in months:
        k = win & (mon == mo); w_use = W[cur.argmax()] if cur.any() else 0.0
        wf_gain[mo] = (np.log((1 - w_use) * q[k] + w_use * p[k]) - np.log(q[k])).sum(); wf_w[mo] = w_use
        cur += np.array([np.log((1 - w) * q[k] + w * p[k]).sum() for w in W])
    for lab, lo, hi in PER:
        sel = win & (yr >= lo) & (yr <= hi); n = int(sel.sum())
        w, a, b = best_ci(ll_curve(p, q, sel))
        r = {"モデル": name, "期間": lab, "レース数": n, "w": w, "w_95%下": a, "w_95%上": b,
             "AI−市場": round(float((np.log(p[sel]) - np.log(q[sel])).mean()), 4),
             "wを使ったときの改善(1レースあたり)": round(float((np.log((1 - w) * q[sel] + w * p[sel]) - np.log(q[sel])).mean()), 5)}
        mm = [x for x in months if lo <= x[:4] <= hi]
        r["過去だけで決めたwでの改善(1レースあたり)"] = round(sum(wf_gain[x] for x in mm) / n, 5)
        r["過去だけで決めたw(期間の最後)"] = wf_w[mm[-1]]
        # (2) 人気帯ごとの w（座標ごとに順番に最大化、3周）
        rsel = np.isin(tr.gid, np.unique(tr.gid[sel])); wb = np.array([w, w, w])
        def LL(wb):
            rr = (1 - wb[band]) * q + wb[band] * p; s = np.add.reduceat(np.where(rsel, rr, 0), tr.start)[tr.gid]
            return np.log(rr[sel] / s[sel]).sum()
        for _ in range(3):
            for j in range(3):
                c = []
                for wv in W:
                    t = wb.copy(); t[j] = wv; c.append(LL(t))
                wb[j] = W[int(np.argmax(c))]
        prof = {}
        for j, bn in enumerate(["1〜3番人気", "4〜6番人気", "7番人気以下"]):
            c = []
            for wv in W:
                t = wb.copy(); t[j] = wv; c.append(LL(t))
            c = np.array(c); okk = np.flatnonzero(c >= c.max() - 1.92)
            r[f"w_{bn}"] = wb[j]; r[f"w_{bn}_95%"] = f"{W[okk.min()]}〜{W[okk.max()]}"
        rows.append(r)
d = pd.DataFrame(rows); out = [x for x in sys.argv[1:] if x.endswith(".csv")]
if out: d.to_csv(out[0], index=False, encoding="utf-8-sig")
pd.set_option("display.width", 300); print(d.T.to_string())
