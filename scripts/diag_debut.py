"""m012 の落ち込みがどのレースに偏っているかを見る（2026-12-08、Muse 039 §4 の切り分け診断）。学習はしない。
  園田・姫路、確定オッズ、m012_full.pkl（2019年1月〜2026年10月）。
  レースを3つに分ける（重ならない）:
    (i)   初出走の馬を含むレース = どこの成績も1走もない馬（all_n_runs が 0）が1頭以上いる
    (ii)  2歳戦 = 出走馬が全員2歳で、(i) に入らないレース
    (iii) それ以外
  AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。w = (1−w)×市場 + w×AI で勝ち馬の対数尤度が最大になる重み。
使い方（keiba_ai で）: python ../keiba_ai_other/scripts/diag_debut.py 出力.csv
"""
import sys
import numpy as np, pandas as pd
W = np.round(np.arange(0, 1.001, .01), 2)
p = pd.read_pickle("experiments/preds/m012_full.pkl")
f = pd.read_pickle("data/dataset.pkl")[["race_id", "horse_id", "age", "all_n_runs"]]
d = p.merge(f, on=["race_id", "horse_id"], how="left"); assert d["age"].notna().all()
print("all_n_runs の欠け:", int(d["all_n_runs"].isna().sum()), " 0の行:", int((d["all_n_runs"] == 0).sum()))
d = d[(d.res_win_odds > 0) & (d.date < "2026-11-01")].copy()
d["q"] = (1 / d.res_win_odds) / (1 / d.res_win_odds).groupby(d.race_id).transform("sum"); d["y"] = (d.res_finish == 1).astype(int)
d["deb"] = (d["all_n_runs"].fillna(0) == 0).astype(int)
g = d.groupby("race_id").agg(deb=("deb", "max"), amax=("age", "max"))
grp = np.where(g.deb == 1, "(i) 初出走の馬を含む", np.where(g.amax == 2, "(ii) 2歳戦（初出走なし）", "(iii) それ以外"))
d["群"] = d["race_id"].map(pd.Series(grp, index=g.index))
rows = []
for lab, lo, hi in (("2019〜2022", "2019", "2023"), ("2023〜2026/10", "2023", "2027"), ("全部", "2019", "2027")):
    for gname in ["(i) 初出走の馬を含む", "(ii) 2歳戦（初出走なし）", "(iii) それ以外", "全体"]:
        x = d[(d.date >= lo) & (d.date < hi)]; x = x if gname == "全体" else x[x["群"] == gname]
        nr = x.race_id.nunique(); w = x[x.y == 1]
        c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W]); kb = c.argmax(); ok = np.flatnonzero(c >= c[kb] - 1.92)
        fav = x.loc[x.groupby("race_id")["res_win_odds"].idxmin()]
        rows.append({"期間": lab, "群": gname, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4),
                     "市場の対数尤度": round(np.log(w.q).sum() / nr, 4), "1番人気の勝率": round(fav.y.mean(), 3), "w": W[kb], "w_95%": f"{W[ok.min()]}〜{W[ok.max()]}"})
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.to_string(index=False))
a = t[t["期間"] == "2019〜2022"].set_index("群"); b = t[t["期間"] == "2023〜2026/10"].set_index("群")
print((b["AI−市場"] - a["AI−市場"]).round(4).rename("AI−市場の変化（マイナス=悪化）").to_string())
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
