"""複勝の測定（相談/012 第2章のA案）（2026-12-08）。
買い方（測る前に固定）: 毎レース、AIの「複勝に入る見込み」が一番高い馬を1頭、100円買う。オッズは使わない。
  回収率   = 実際の複勝の払戻の合計 ÷ 買った金額（入らなければ0円）
  的中率   = 選んだ馬に複勝の払戻があった割合
  的中倍率 = 的中した数 ÷ 市場の見込みの合計
  市場の見込み = 単勝の確定オッズから作った勝率（1/オッズをレース内で合計1に直す）を、Plackett-Luce の仮定で
                「3着以内（5〜7頭のレースは2着以内）に入る確率」に直したもの。近似。複勝の市場そのものではない。
  w_place  = r = (1−w)×市場の見込み + w×AIの見込み。全馬の「入った/入らない」の対数尤度が一番大きくなる w（副次的な数字）。
             AIの見込みは、レースごとに合計が3（または2）になるように直してから混ぜる。
比較のため、同じレースで「単勝1番人気を1頭買う」場合も出す（市場の物差し。AIの見込みには使っていない）。
5頭未満のレース、複勝の払戻がデータにないレースは対象外（数を出す）。
使い方: python scripts/muse_place_eval.py lin04place [出力.csv]
"""
import os, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全")
sys.path.insert(0, "scripts"); import region
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER = [("2006〜2012", "2006", "2012"), ("2013〜2018", "2013", "2018"), ("2019〜2022", "2019", "2022"), ("2023〜2026", "2023", "2026"), ("全部", "2006", "2026")]
W = np.round(np.arange(0, 1.0001, 0.01), 2)


def pl_topk(p, k):
    """勝率 p（合計1）の馬それぞれが k 着以内に入る確率（Plackett-Luce）。"""
    n = len(p); out = p.copy()
    A = p[:, None] * p[None, :] / (1 - p[:, None])            # A[j,i] = jが1着→iが2着
    np.fill_diagonal(A, 0); out += A.sum(axis=0)
    if k >= 3:
        for j in range(n):
            for kk in range(n):
                if kk == j: continue
                den = 1 - p[j] - p[kk]
                if den <= 1e-12: continue
                t = p[j] * p[kk] / (1 - p[j]) / den
                add = t * p; add[j] = add[kk] = 0
                out += add
    return np.clip(out, 1e-9, 1 - 1e-9)


name = [x for x in sys.argv[1:] if not x.endswith(".csv")][0]
d = pd.read_pickle(region.DATA / f"{name}_place.pkl")
d["race_id"] = d["race_id"].astype(str)
pay = pd.read_csv(os.path.join(ROOT, "reports", "兵庫全", "他AI向け", "生データ", "払戻.csv"), dtype=str, encoding="utf-8-sig")
pay = pay[pay["res_bet_type"] == "複勝"]
pmap = {}
for rid, nums, pays in zip(pay["race_id"], pay["res_numbers"], pay["res_payout"]):
    ns = str(nums).split(); ps = [x.replace("円", "").replace(",", "") for x in str(pays).split()]
    if len(ns) == len(ps) and ns:
        pmap[rid] = {int(a): float(b) for a, b in zip(ns, ps) if a.isdigit() and b.replace(".", "").isdigit()}
n_all = d["race_id"].nunique()
bad_odds = d.groupby("race_id")["res_win_odds"].transform(lambda s: (~(s > 0)).any())
d = d[~bad_odds & d["race_id"].isin(pmap.keys())].sort_values(["race_id", "umaban"]).reset_index(drop=True)
print(f"対象 {d['race_id'].nunique()}レース（予想した {n_all}レースのうち。外したのは、単勝オッズが欠けた馬のいるレースと、複勝の払戻がデータにないレース）")

rows = []
for rid, g in d.groupby("race_id", sort=False):
    k = int(g["k"].iloc[0]); o = g["res_win_odds"].to_numpy(dtype=float)
    q1 = (1 / o) / (1 / o).sum(); qk = pl_topk(q1, k)
    p = g["p_place"].to_numpy(dtype=float); pn = np.clip(p * k / p.sum(), 1e-9, 1 - 1e-9)
    y = g["y_place"].to_numpy(dtype=float); um = g["umaban"].to_numpy().astype(int); pm = pmap[rid]
    i, f = int(np.argmax(p)), int(np.argmax(q1))
    rank = pd.Series(o).rank(method="first").to_numpy()
    rows.append({"race_id": rid, "date": str(g["date"].iloc[0]), "k": k,
                 "ai_pay": pm.get(um[i], 0.0), "ai_q": qk[i], "ai_rank": rank[i], "ai_odds": o[i],
                 "fav_pay": pm.get(um[f], 0.0), "fav_q": qk[f],
                 "ll": [float((y * np.log((1 - w) * qk + w * pn) + (1 - y) * np.log(1 - ((1 - w) * qk + w * pn))).sum()) for w in W]})
R = pd.DataFrame(rows); LL = np.array(R.pop("ll").tolist())
R["yr"] = R["date"].str[:4]; R["場"] = np.where(R["race_id"].str[4:6] == "50", "園田", "姫路")
R.to_pickle(region.DATA / f"{name}_place_eval.pkl")

out = []
for ba in ("園田", "姫路"):
    for lab, a, b in PER:
        m = ((R["場"] == ba) & (R["yr"] >= a) & (R["yr"] <= b)).to_numpy()
        if m.sum() < 200: continue
        r = R[m]; c = LL[m].sum(axis=0); kbest = c.argmax(); ok = np.flatnonzero(c >= c[kbest] - 1.92)
        hit, fhit = (r["ai_pay"] > 0), (r["fav_pay"] > 0)
        out.append({"場": ba, "期間": lab, "レース数": int(m.sum()),
                    "AI_回収率": round(r["ai_pay"].sum() / len(r), 1), "AI_的中率": round(hit.mean(), 3), "AI_的中倍率": round(hit.sum() / r["ai_q"].sum(), 3),
                    "AI_選んだ馬の単勝オッズ中央値": round(float(r["ai_odds"].median()), 1), "AI_1番人気を選んだ割合": round(float((r["ai_rank"] == 1).mean()), 3),
                    "1番人気_回収率": round(r["fav_pay"].sum() / len(r), 1), "1番人気_的中率": round(fhit.mean(), 3), "1番人気_的中倍率": round(fhit.sum() / r["fav_q"].sum(), 3),
                    "w_place": W[kbest], "w_place_95%": f"{W[ok.min()]}〜{W[ok.max()]}",
                    "wを使ったときの改善(1レースあたり)": round((c[kbest] - c[0]) / m.sum(), 5)})
o = pd.DataFrame(out); pd.set_option("display.width", 250)
print(o.to_string(index=False))
# 選んだ馬の単勝人気帯別（園田）
bands = []
for lab, a, b in PER:
    for bl, lo, hi in (("1番人気", 1, 1), ("2〜3番人気", 2, 3), ("4番人気以下", 4, 99)):
        r = R[(R["場"] == "園田") & (R["yr"] >= a) & (R["yr"] <= b) & R["ai_rank"].between(lo, hi)]
        if len(r) == 0: continue
        hit = r["ai_pay"] > 0
        bands.append({"期間": lab, "選んだ馬の単勝人気": bl, "点数": len(r), "回収率": round(r["ai_pay"].sum() / len(r), 1),
                      "的中率": round(hit.mean(), 3), "的中倍率": round(hit.sum() / r["ai_q"].sum(), 3)})
bd = pd.DataFrame(bands); print(bd.to_string(index=False))
csv = [x for x in sys.argv[1:] if x.endswith(".csv")]
if csv:
    o.to_csv(csv[0], index=False, encoding="utf-8-sig"); bd.to_csv(csv[0].replace(".csv", "_人気帯別.csv"), index=False, encoding="utf-8-sig")
