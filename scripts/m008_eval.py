"""m008 系（LightGBM）のモデルを同じ物差しで並べる（2026-12-08）。園田・姫路、確定オッズ。
  名前=パス の形で渡す。パスは arena.py の予想（.pkl、p 列）か、lgb_walk.py の出力（*_contrib.pkl、meta の p 列）。
  どのモデルにも入っているレースだけで比べる（2026年10月まで）。
  本命ルール = レースの中で期待値が一番高い1頭を選び、それが期待値1.2以上・50倍未満なら買う
  ルール③ = 10〜20倍かつ期待値1.2以上に絞り、その中で期待値最大の1頭 / B = 期待値1.1以上かつ勝率10%以上に絞り、最大の1頭 / A = 期待値1.1以上に絞り、最大の1頭
  的中倍率 = 当たった数 ÷ 市場の見込み（q の合計）。AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。
  w = (1−w)×市場 + w×AI で勝ち馬の対数尤度が最大になる重み、95%の幅は最大から1.92下がるまで。
使い方: python scripts/m008_eval.py m008_10y=../keiba_ai/experiments/preds/m008_10y.pkl+../keiba_ai/experiments/preds/m008_10y_final.pkl m008d=data/兵庫全/m008d_contrib.pkl 出力.csv
"""
import sys
import numpy as np, pandas as pd

W = np.round(np.arange(0, 1.001, .01), 2)
PER = [(str(y), str(y), str(y)) for y in range(2019, 2027)] + [("2019〜2025", "2019", "2025"), ("2023〜2026", "2023", "2026"), ("全部", "2019", "2026")]


def read(path):
    fs = []
    for p in path.split("+"):
        z = pd.read_pickle(p)
        fs.append(z["meta"] if isinstance(z, dict) else z)
    d = pd.concat(fs, ignore_index=True)[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "p"]]
    d["race_id"] = d["race_id"].astype(str)
    d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < "2026-11-01")].drop_duplicates(["race_id", "horse_id"])
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum")
    return d


models = {a.split("=")[0]: read(a.split("=")[1]) for a in sys.argv[1:] if "=" in a}
common = set.intersection(*[set(d["race_id"]) for d in models.values()])
rows = []
for name, d in models.items():
    d = d[d["race_id"].isin(common)].copy()
    d["q"] = (1 / d["res_win_odds"]) / (1 / d["res_win_odds"]).groupby(d["race_id"]).transform("sum")
    d["y"] = (d["res_finish"] == 1).astype(int); d["yr"] = d["date"].astype(str).str[:4]; d["ev"] = d["p"] * d["res_win_odds"]
    d["場"] = np.where(d["race_id"].str[4:6] == "50", "園田", "姫路")
    for ba in ("園田・姫路", "園田"):
        b = d if ba == "園田・姫路" else d[d["場"] == "園田"]
        for lab, lo, hi in PER:
            x = b[(b.yr >= lo) & (b.yr <= hi)]
            if x.empty: continue
            nr = x.race_id.nunique(); w = x[x.y == 1]
            c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W]); kb = c.argmax(); ok = np.flatnonzero(c >= c[kb] - 1.92)
            r = {"モデル": name, "場": ba, "期間": lab, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4),
                 "w": W[kb], "w_95%": f"{W[ok.min()]}〜{W[ok.max()]}"}
            top = x["ev"] == x.groupby("race_id")["ev"].transform("max")
            for nm, cand in (("本命", top & (x.ev >= 1.2) & (x.res_win_odds < 50)), ("③", (x.res_win_odds >= 10) & (x.res_win_odds < 20) & (x.ev >= 1.2)),
                             ("B", (x.ev >= 1.1) & (x.p >= 0.10)), ("A", x.ev >= 1.1)):
                cc = x[cand]; p = cc.loc[cc.groupby("race_id")["ev"].idxmax()] if len(cc) else cc
                r[nm + "_点数"] = len(p); r[nm + "_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1)
                r[nm + "_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
            rows.append(r)
t = pd.DataFrame(rows); pd.set_option("display.width", 320); pd.set_option("display.max_rows", 200)
print(t[t["場"] == "園田・姫路"].sort_values(["期間", "モデル"]).to_string(index=False))
print(t[(t["場"] == "園田") & t["期間"].isin(["2019〜2025", "2023〜2026", "全部"])].sort_values(["期間", "モデル"]).to_string(index=False))
# 2つのモデルの買い目がどれだけ重なるか（本命ルール）
if len(models) == 2:
    picks = []
    for name, d in models.items():
        d = d[d["race_id"].isin(common)].copy(); d["ev"] = d["p"] * d["res_win_odds"]
        top = d.loc[d.groupby("race_id")["ev"].idxmax()]; top = top[(top.ev >= 1.2) & (top.res_win_odds < 50)]
        picks.append(set(zip(top.race_id, top.horse_id)))
    print(f"本命ルールの買い目: {len(picks[0])}点 と {len(picks[1])}点、同じ馬 {len(picks[0] & picks[1])}点")
out = [a for a in sys.argv[1:] if a.endswith(".csv")]
if out: t.to_csv(out[0], index=False, encoding="utf-8-sig")
