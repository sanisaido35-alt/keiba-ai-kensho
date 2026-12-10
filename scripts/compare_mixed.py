"""混ぜた学習（1体）と地区ごとの学習（1体）の比較（2026-12-10、Muse 058 §4.2・069 §4・071 §1）。確定オッズ、2026年10月まで。
  m012 = experiments/<地区>/preds/m012_full.pkl（5体の合議）。ファイルがそろったモデルだけ並べ、全部のモデルに共通するレース・馬だけで比べる。
  地区ごと = experiments/<地区>/preds/m008_10y_s1_full.pkl / 混ぜた = experiments/mixed/preds/m008_10y_s1_mix_<地区>.pkl
  同じレース・同じ馬だけで比べる。AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。w = 市場とAIを混ぜるときのAIの重み。
  B = 期待値1.1以上かつ勝率10%以上に絞り期待値最大 / ③ = 10〜20倍かつ期待値1.2以上に絞り期待値最大 /
  本命 = 期待値が一番高い1頭を先に決め、期待値1.2以上かつ50倍未満なら買う。的中倍率 = 当たった数 ÷ 市場の見込み。
"""
import sys, numpy as np, pandas as pd
REG = ["兵庫", "高知", "佐賀", "東海", "金沢", "北海道", "岩手", "南関東"]
TR = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀"}
PER = [("全部", "2019-01-01", "2026-11-01"), ("確認の期間", "2025-11-20", "2026-11-01")]
W = np.round(np.arange(0, 1.001, .01), 2)
def prep(path, reg):
    d = pd.read_pickle(path); d = d[(d.res_win_odds > 0) & (d.date.astype(str) < "2026-11-01")].copy()
    d["race_id"] = d.race_id.astype(str); d["地区"] = reg; d["場"] = d.race_id.str[4:6].map(TR)
    return d[["race_id", "horse_id", "date", "地区", "場", "res_finish", "res_win_odds", "p"]]
rows = []
both = {}
import os
MODELS = [("地区ごと", "experiments/{r}/preds/m008_10y_s1_full.pkl"), ("混ぜた", "experiments/mixed/preds/m008_10y_s1_mix_{r}.pkl"), ("m012", "{m012}"), ("混ぜたm012", "experiments/mixed/preds/m012_mix_{r}.pkl")]
M012 = lambda r: "../keiba_ai/experiments/preds/m012_full.pkl" if r == "兵庫" else f"experiments/{r}/preds/m012_full.pkl"  # 兵庫のm012は元の置き場にある（同じ150,212行）
fmt = lambda pat, r: pat.format(r=r, m012=M012(r))
for nm, pat in [m for m in MODELS if all(os.path.exists(fmt(m[1], r)) for r in REG)]:
    both[nm] = pd.concat([prep(fmt(pat, r), r) for r in REG], ignore_index=True)
key = None
for d in both.values():
    k = d[["race_id", "horse_id"]]; key = k if key is None else key.merge(k)
for nm, d in both.items():
    d = d.merge(key); d["p"] = d.p / d.groupby("race_id").p.transform("sum")
    d["q"] = (1 / d.res_win_odds) / (1 / d.res_win_odds).groupby(d.race_id).transform("sum"); d["y"] = (d.res_finish == 1).astype(int); d["ev"] = d.p * d.res_win_odds
    units = [("全部の場", d), ("兵庫", d[d.地区 == "兵庫"]), ("盛岡", d[d.場 == "盛岡"])] + [(r, d[d.地区 == r]) for r in REG if r != "兵庫"]
    for un, u in units:
        for lab, lo, hi in PER:
            x = u[(u.date.astype(str) >= lo) & (u.date.astype(str) < hi)]; nr = x.race_id.nunique(); w = x[x.y == 1]
            c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W])
            r = {"モデル": nm, "範囲": un, "期間": lab, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4), "w": W[c.argmax()]}
            top = x.loc[x.groupby("race_id").ev.idxmax()]
            pick = lambda c: c.loc[c.groupby("race_id").ev.idxmax()] if len(c) else c
            for bn, p in (("本命", top[(top.ev >= 1.2) & (top.res_win_odds < 50)]), ("B", pick(x[(x.ev >= 1.1) & (x.p >= 0.10)])),
                          ("③", pick(x[(x.res_win_odds >= 10) & (x.res_win_odds < 20) & (x.ev >= 1.2)]))):
                r[bn + "_点数"] = len(p); r[bn + "_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1); r[bn + "_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
            rows.append(r)
t = pd.DataFrame(rows).sort_values(["範囲", "期間", "モデル"], kind="stable"); pd.set_option("display.width", 300); pd.set_option("display.max_rows", 100)
print(t.to_string(index=False))
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
