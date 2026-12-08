"""2つのモデルの買い目がどれだけ入れ替わるかを見る（2026-12-08、Muse 031 §2 の列抜きテスト用）。園田・姫路、確定オッズ。
  買い方B = 期待値1.1以上かつ勝率10%以上に絞り、その中で期待値最大の1頭 / ③ = 10〜20倍かつ期待値1.2以上に絞り、期待値最大の1頭。
  「同じ馬」= 両方が同じレースの同じ馬を買った点数。入れ替わり = 片方だけが買った点数。
  10〜20倍の馬の勝率の動き = |pB − pA| ÷ pA の中央値。
使い方: python scripts/swap_check.py A.pkl B.pkl [出力.csv]
"""
import sys
import numpy as np, pandas as pd


def read(path):
    d = pd.read_pickle(path); d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < "2026-11-01")].copy()
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum"); d["ev"] = d["p"] * d["res_win_odds"]; d["y"] = (d["res_finish"] == 1).astype(int)
    return d


a, b = read(sys.argv[1]), read(sys.argv[2])
m = a.merge(b[["race_id", "horse_id", "p"]], on=["race_id", "horse_id"], suffixes=("", "_b")); assert len(m) == len(a) == len(b)
z = m[(m.res_win_odds >= 10) & (m.res_win_odds < 20)]; rel = (z.p_b - z.p).abs() / z.p
print(f"10〜20倍の馬 {len(z)}頭: 勝率の動きの中央値 {rel.median()*100:.2f}%、9割の馬が {rel.quantile(.9)*100:.2f}% 以内")
rel = (m.p_b - m.p).abs() / m.p; print(f"全部の馬 {len(m)}頭: 中央値 {rel.median()*100:.2f}%")
rows = []
for rn, f in (("B", lambda d: (d.ev >= 1.1) & (d.p >= 0.10)), ("③", lambda d: (d.res_win_odds >= 10) & (d.res_win_odds < 20) & (d.ev >= 1.2))):
    pk = []
    for d in (a, b):
        c = d[f(d)]; pk.append(c.loc[c.groupby("race_id")["ev"].idxmax()])
    sa, sb = set(zip(pk[0].race_id, pk[0].horse_id)), set(zip(pk[1].race_id, pk[1].horse_id))
    only = [p[[k not in o for k in zip(p.race_id, p.horse_id)]] for p, o in ((pk[0], sb), (pk[1], sa))]
    roi = lambda p: round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1)
    rows.append({"ルール": rn, "A_点数": len(sa), "B_点数": len(sb), "同じ馬": len(sa & sb), "Aだけ": len(sa - sb), "Bだけ": len(sb - sa),
                 "入れ替わりの割合%": round(len(sa - sb) / len(sa) * 100, 1), "Aだけの回収率": roi(only[0]), "Bだけの回収率": roi(only[1])})
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.to_string(index=False))
if len(sys.argv) > 3: t.to_csv(sys.argv[3], index=False, encoding="utf-8-sig")
