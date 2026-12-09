"""盛岡を芝とダートに分けた表（2026-12-09、Muse 069 §5）。学習はしない。
  予想は岩手だけで学習したm012（experiments/岩手/preds/m012_full.pkl、確定オッズ、2026年10月まで）。芝・ダートは history.db の races.surface。
  B = 期待値1.1以上かつ勝率10%以上に絞り期待値最大 / ③ = 10〜20倍かつ期待値1.2以上に絞り期待値最大 /
  本命 = 期待値が一番高い1頭を先に決め、期待値1.2以上かつ50倍未満なら買う。的中倍率 = 当たった数 ÷ 市場の見込み。
  AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。
"""
import sqlite3, numpy as np, pandas as pd
d = pd.read_pickle("experiments/岩手/preds/m012_full.pkl"); d = d[(d.res_win_odds > 0) & (d.date.astype(str) < "2026-11-01")].copy()
d["race_id"] = d.race_id.astype(str)
s = pd.read_sql("select race_id, surface from races", sqlite3.connect("data/history.db")); s["race_id"] = s.race_id.astype(str)
d = d.merge(s, on="race_id", how="left"); d["場"] = d.race_id.str[4:6].map({"35": "盛岡", "36": "水沢"})
d["p"] = d.p / d.groupby("race_id").p.transform("sum"); d["q"] = (1 / d.res_win_odds) / (1 / d.res_win_odds).groupby(d.race_id).transform("sum")
d["y"] = (d.res_finish == 1).astype(int); d["ev"] = d.p * d.res_win_odds
rows = []
for (t, sf), x in d.groupby(["場", d.surface.fillna("不明")]):
    w = x[x.y == 1]; nr = x.race_id.nunique(); r = {"場": t, "芝ダ": sf, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4)}
    top = x.loc[x.groupby("race_id").ev.idxmax()]
    for nm, p in (("本命", top[(top.ev >= 1.2) & (top.res_win_odds < 50)]),
                  ("B", (lambda c: c.loc[c.groupby("race_id").ev.idxmax()] if len(c) else c)(x[(x.ev >= 1.1) & (x.p >= 0.10)])),
                  ("③", (lambda c: c.loc[c.groupby("race_id").ev.idxmax()] if len(c) else c)(x[(x.res_win_odds >= 10) & (x.res_win_odds < 20) & (x.ev >= 1.2)]))):
        r[nm + "_点数"] = len(p); r[nm + "_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1); r[nm + "_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
    rows.append(r)
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.to_string(index=False))
import sys
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
