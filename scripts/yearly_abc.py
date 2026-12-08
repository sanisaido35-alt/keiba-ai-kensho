"""m012 を2026年まで回した結果の年ごとの表と、Muse 035 §1・§3 の判定（2026-12-08）。園田・姫路、確定オッズ。
  (a) 1体のAI−市場: 2025-11-19 までは種0〜5の6回の平均。それ以降は m008_10y の1回分（勝率の強さは2025年11月時点の値で固定）。
  (b) m012（5体の合議、k=1）のAI−市場。 (b0) 割り引きなし（k=0、保存してある5体の平均から作り直し）。
  (c) 市場の強さ: 勝ち馬に市場がつけていた勝率の対数の平均（0に近いほど市場がよく当てている）と、1番人気の勝率。
  AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。オッズは勝率に使っていない。
  買い方B = 期待値1.1以上かつ勝率10%以上に絞り、その中で期待値最大の1頭 / ③ = 10〜20倍かつ期待値1.2以上に絞り、期待値最大の1頭。
使い方（keiba_ai で）: python ../keiba_ai_other/scripts/yearly_abc.py 出力.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import arena
P = Path("experiments/preds"); CUT = "2025-11-20"; END = "2026-11-01"
W = np.round(np.arange(0, 1.001, .01), 2)


def prep(d):
    d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < END)].copy()
    d["race_id"] = d["race_id"].astype(str)
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum")
    d["q"] = (1 / d["res_win_odds"]) / (1 / d["res_win_odds"]).groupby(d["race_id"]).transform("sum")
    d["y"] = (d["res_finish"] == 1).astype(int); d["ev"] = d["p"] * d["res_win_odds"]
    return d


full = pd.read_pickle(P / "m012_full.pkl"); old = pd.read_pickle(P / "m012.pkl")
mm = full.merge(old[["race_id", "horse_id", "p"]], on=["race_id", "horse_id"], suffixes=("", "_old"))
print("m012_full と m012（〜2025-11-19）の勝率の差の最大:", float((mm["p"] - mm["p_old"]).abs().max()), len(mm), len(old))
k0 = full[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win", "month"]].assign(raw=np.exp(full["ens_mean"]))
k0["p_raw"] = arena.norm(k0["raw"], k0["race_id"])
arena.walk_choose(k0, lambda x, t: arena.power_norm(x["p_raw"], x["race_id"], t), arena.TEMPS, "p")
k0["p"] = k0["p"].fillna(k0["p_raw"])
B, B0 = prep(full), prep(k0)
seeds = [prep(pd.read_pickle(P / f)) for f in ["m008_10y.pkl"] + [f"m008_10y_s{i}.pkl" for i in range(1, 6)]]
fin = prep(pd.read_pickle(P / "m008_10y_final.pkl"))
PER = [(str(y), f"{y}-01-01", f"{y+1}-01-01") for y in range(2019, 2025)] + [("2025（〜11/19）", "2025-01-01", CUT), ("2025/11/20〜2026/10", CUT, END),
       ("2019〜2022", "2019-01-01", "2023-01-01"), ("2023〜2026/10", "2023-01-01", END), ("全部", "2019-01-01", END)]


def ll(d, lo, hi):
    x = d[(d.date.astype(str) >= lo) & (d.date.astype(str) < hi)]; w = x[x.y == 1]
    return np.log(w.p).sum() - np.log(w.q).sum(), x.race_id.nunique()


def rule(x, cand):
    c = x[cand]; p = c.loc[c.groupby("race_id")["ev"].idxmax()] if len(c) else c
    return len(p), round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1), round(p.y.sum() / max(p.q.sum(), 1e-9), 3)


rows = []
for lab, lo, hi in PER:
    x = B[(B.date.astype(str) >= lo) & (B.date.astype(str) < hi)]; nr = x.race_id.nunique(); w = x[x.y == 1]
    # (a): 区切りの前は6回の平均、後は1回分。期間がまたがるときはレース数で足し合わせる
    sa = np.mean([ll(s, lo, min(hi, CUT))[0] for s in seeds]) if lo < CUT else 0.0
    sa += ll(fin, max(lo, CUT), hi)[0] if hi > CUT else 0.0
    na = (ll(seeds[0], lo, min(hi, CUT))[1] if lo < CUT else 0) + (ll(fin, max(lo, CUT), hi)[1] if hi > CUT else 0)
    c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W]); kb = c.argmax(); ok = np.flatnonzero(c >= c[kb] - 1.92)
    fav = x.loc[x.groupby("race_id")["res_win_odds"].idxmin()]
    r = {"期間": lab, "レース数": nr, "(a)のレース数": na, "(a)1体": round(sa / max(na, 1), 4), "(b)m012": round(ll(B, lo, hi)[0] / nr, 4),
         "(b0)割り引きなし": round(ll(B0, lo, hi)[0] / nr, 4), "(c)市場の対数尤度": round(np.log(w.q).sum() / nr, 4), "(c)1番人気の勝率": round(fav.y.mean(), 3),
         "w": W[kb], "w_95%": f"{W[ok.min()]}〜{W[ok.max()]}"}
    r["(b)−(a)"] = round(r["(b)m012"] - r["(a)1体"], 4)
    for nm, d in (("m012", x), ("k0", B0[(B0.date.astype(str) >= lo) & (B0.date.astype(str) < hi)])):
        for rn, cand in (("B", (d.ev >= 1.1) & (d.p >= 0.10)), ("③", (d.res_win_odds >= 10) & (d.res_win_odds < 20) & (d.ev >= 1.2))):
            n, roi, hr = rule(d, cand); r[f"{nm}_{rn}_点数"], r[f"{nm}_{rn}_回収率"], r[f"{nm}_{rn}_的中倍率"] = n, roi, hr
    rows.append(r)
t = pd.DataFrame(rows); pd.set_option("display.width", 400); print(t.to_string(index=False))
# 園田だけ 2023〜2026/10
s = B[(B.race_id.str[4:6] == "50") & (B.date.astype(str) >= "2023-01-01")]
for y in ("2023", "2024", "2025", "2026"):
    z = s[s.date.astype(str).str[:4] == y]; w = z[z.y == 1]; nr = z.race_id.nunique()
    print("園田", y, nr, "AI−市場", round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4), "B", rule(z, (z.ev >= 1.1) & (z.p >= 0.10)), "③", rule(z, (z.res_win_odds >= 10) & (z.res_win_odds < 20) & (z.ev >= 1.2)))
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
