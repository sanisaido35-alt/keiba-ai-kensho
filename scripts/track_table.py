"""全14場の集計: m012 を地区ごとに学習した予想を、場ごとの表にする（2026-12-09、Muse 048 §3・050 §3）。確定オッズ、2026年10月まで。
  場は race_id の5〜6文字目（30門別 35盛岡 36水沢 42浦和 43船橋 44大井 45川崎 46金沢 47笠松 48名古屋 50園田 51姫路 54高知 55佐賀）。
  期間: 全部（2019年1月〜2026年10月）/ 2019〜2022 / 選ぶ期間（2023年〜2025年11月19日）/ 確認の期間（2025年11月20日〜2026年10月）
  AI−市場 = 勝ち馬の対数尤度の差（1レースあたり）。w = (1−w)×市場 + w×AI で勝ち馬の対数尤度が最大になる重み（95%の幅は最大から1.92下がるまで）。
  買い方B = 期待値1.1以上かつ勝率10%以上に絞り、その中で期待値最大の1頭 / ③ = 10〜20倍かつ期待値1.2以上に絞り、期待値最大の1頭。
  本命ルール = レースの中で期待値が一番高い1頭を先に決め、その馬が期待値1.2以上かつ50倍未満なら買う（参考。採否の判定には使わない）。
  的中倍率 = 当たった数 ÷ 市場の見込み（損益の境目は約1.27）。オッズは勝率に使っていない。
使い方: python scripts/track_table.py 出力.csv        予想のある地区だけ出す
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
TR = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋",
      "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀"}
SRC = {"兵庫": ROOT.parent / "keiba_ai" / "experiments" / "preds" / "m012_full.pkl"}
for r in ("高知", "佐賀", "東海", "金沢", "北海道", "岩手", "南関東"):
    SRC[r] = ROOT / "experiments" / r / "preds" / "m012_full.pkl"
PER = [("全部", "2019-01-01", "2026-11-01"), ("2019〜2022", "2019-01-01", "2023-01-01"), ("選ぶ期間 2023〜2025/11/19", "2023-01-01", "2025-11-20"),
       ("確認の期間 2025/11/20〜2026/10", "2025-11-20", "2026-11-01")]
W = np.round(np.arange(0, 1.001, .01), 2)
rows = []
for reg, path in SRC.items():
    if not path.exists():
        print(reg, "まだ予想がない"); continue
    d = pd.read_pickle(path); d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < "2026-11-01")].copy()
    d["race_id"] = d["race_id"].astype(str); d["場"] = d["race_id"].str[4:6].map(TR)
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum"); d["q"] = (1 / d["res_win_odds"]) / (1 / d["res_win_odds"]).groupby(d["race_id"]).transform("sum")
    d["y"] = (d["res_finish"] == 1).astype(int); d["ev"] = d["p"] * d["res_win_odds"]
    units = [(f"{reg}（地区の合計）", d)] if d["場"].nunique() > 1 else []
    units += [(t, g) for t, g in d.groupby("場")]
    for name, u in units:
        for lab, lo, hi in PER:
            x = u[(u.date.astype(str) >= lo) & (u.date.astype(str) < hi)]; nr = x.race_id.nunique()
            if nr == 0: continue
            w = x[x.y == 1]; c = np.array([np.log((1 - k) * w.q + k * w.p).sum() for k in W]); kb = c.argmax(); ok = np.flatnonzero(c >= c[kb] - 1.92)
            fav = x.loc[x.groupby("race_id")["res_win_odds"].idxmin()]
            r = {"地区": reg, "場": name, "期間": lab, "レース数": nr, "AI−市場": round((np.log(w.p).sum() - np.log(w.q).sum()) / nr, 4), "w": W[kb],
                 "w_下の端": W[ok.min()], "w_上の端": W[ok.max()], "1番人気の勝率": round(fav.y.mean(), 3)}
            for nm, cand in (("B", (x.ev >= 1.1) & (x.p >= 0.10)), ("③", (x.res_win_odds >= 10) & (x.res_win_odds < 20) & (x.ev >= 1.2))):
                cc = x[cand]; p = cc.loc[cc.groupby("race_id")["ev"].idxmax()] if len(cc) else cc
                r[nm + "_点数"], r[nm + "_的中"] = len(p), int(p.y.sum())
                r[nm + "_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1); r[nm + "_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
            # 本命ルール（参考、059）: レースの中で期待値が一番高い1頭を先に決め、その馬が期待値1.2以上かつ50倍未満なら買う
            top = x.loc[x.groupby("race_id")["ev"].idxmax()]; p = top[(top.ev >= 1.2) & (top.res_win_odds < 50)]
            r["本命_点数"], r["本命_的中"] = len(p), int(p.y.sum())
            r["本命_回収率"] = round((p.y * p.res_win_odds).sum() / max(len(p), 1) * 100, 1); r["本命_的中倍率"] = round(p.y.sum() / max(p.q.sum(), 1e-9), 3)
            rows.append(r)
t = pd.DataFrame(rows); pd.set_option("display.width", 330); pd.set_option("display.max_rows", 300)
print(t.to_string(index=False))
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
