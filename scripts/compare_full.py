"""2026年まで回したモデルを、同じ期間の区切りで並べる（2026-12-09）。園田・姫路、確定オッズ、2026年10月まで。
  期間: 年ごと / 2019〜2022 / 2023〜2026/10 / 2025/11/20〜2026/10（選ぶのに使っていない期間）/ 全部
  AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。w = (1−w)×市場 + w×AI で勝ち馬の対数尤度が最大になる重み（95%の幅は最大から1.92下がるまで）。
  買い方B = 期待値1.1以上かつ勝率10%以上に絞り、その中で期待値最大の1頭 / ③ = 10〜20倍かつ期待値1.2以上に絞り、期待値最大の1頭。
  本命（参考）= レースの中で期待値最大の1頭が、期待値1.2以上・50倍未満なら買う。的中倍率 = 当たった数 ÷ 市場の見込み。
使い方: python scripts/compare_full.py 名前=パス 名前=パス … [出力.csv]
"""
import sys
import numpy as np, pandas as pd
W = np.round(np.arange(0, 1.001, .01), 2)
PER = [(str(y), f"{y}-01-01", f"{y+1}-01-01") for y in range(2019, 2027)] + [("2019〜2022", "2019-01-01", "2023-01-01"), ("2023〜2026/10", "2023-01-01", "2026-11-01"),
       ("2025/11/20〜2026/10", "2025-11-20", "2026-11-01"), ("全部", "2019-01-01", "2026-11-01")]
rows = []
for a in [x for x in sys.argv[1:] if "=" in x]:
    name, path = a.split("=")
    d = pd.read_pickle(path); d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < "2026-11-01")].copy()
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum"); d["q"] = (1 / d["res_win_odds"]) / (1 / d["res_win_odds"]).groupby(d["race_id"]).transform("sum")
    d["y"] = (d["res_finish"] == 1).astype(int); d["ev"] = d["p"] * d["res_win_odds"]
    for lab, lo, hi in PER:
        x = d[(d.date.astype(str) >= lo) & (d.date.astype(str) < hi)]; nr = x.race_id.nunique(); w = x[x.y == 1]
        c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W]); kb = c.argmax(); ok = np.flatnonzero(c >= c[kb] - 1.92)
        r = {"モデル": name, "期間": lab, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4), "w": W[kb], "w_95%": f"{W[ok.min()]}〜{W[ok.max()]}"}
        top = x["ev"] == x.groupby("race_id")["ev"].transform("max")
        for nm, cand in (("B", (x.ev >= 1.1) & (x.p >= 0.10)), ("③", (x.res_win_odds >= 10) & (x.res_win_odds < 20) & (x.ev >= 1.2)), ("本命", top & (x.ev >= 1.2) & (x.res_win_odds < 50))):
            cc = x[cand]; p = cc.loc[cc.groupby("race_id")["ev"].idxmax()] if len(cc) else cc
            r[nm + "_点数"], r[nm + "_的中"] = len(p), int(p.y.sum())
            r[nm + "_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1); r[nm + "_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
        rows.append(r)
t = pd.DataFrame(rows); pd.set_option("display.width", 330); pd.set_option("display.max_rows", 200)
print(t.sort_values(["期間", "モデル"]).to_string(index=False))
out = [a for a in sys.argv[1:] if a.endswith(".csv")]
if out: t.to_csv(out[0], index=False, encoding="utf-8-sig")
