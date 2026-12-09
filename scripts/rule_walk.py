"""買い方の線を、毎月「過去12か月だけ」で選び直す手順の成績を出す（2026-12-09、Muse 032 §4・052 §1）。学習はしない。
  予想は m012 を地区ごとに学習したもの（m012_full.pkl、確定オッズ、2026年10月まで）。オッズは勝率に使っていない。
  候補の線は36通りで固定: 期待値の下限{1.1,1.2,1.3} × AI勝率の下限{なし,0.10} × オッズの上限{20倍,50倍,なし} × オッズの下限{なし,10倍}。
    どれも「条件で絞る → その中で期待値が一番高い1頭」（1レース1頭）。
  選び方: 毎月1日に、前月までの12か月の成績で、点数100点以上の候補のうち「回収率の95%区間の下の端」が一番高いものを選び、その月に使う。
    同じなら点数が多いほう。100点以上の候補が1つもなければ、その月は買わない。
  2系統: 共通系 = 全部の場をまとめた過去12か月で1つ選ぶ / 場ごと系 = 場ごとの過去12か月で選ぶ（買い方Bの過去12か月の点数が600点未満の場は共通系の線を使う）。
  場の単位: 兵庫は園田・姫路をまとめて1つ。ほかは場ごと。
  出すもの: 手順どおりに選び続けたときの通算（2021年1月〜2026年10月）。比較用に、同じ期間の 買い方B・ルール③（線を固定）も出す。
  本命ルール（固定）= レースの中で期待値が一番高い1頭を先に決め、その馬が期待値1.2以上かつ50倍未満なら買う（参考）。
  的中倍率 = 当たった数 ÷ 市場の見込み。回収率の95%区間 = 1点ごとの払戻のばらつきから（平均 ± 1.96×標準偏差÷√点数）。
使い方: python scripts/rule_walk.py 出力.csv
"""
import sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
TR = {"30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋", "54": "高知", "55": "佐賀"}
SRC = {"兵庫": ROOT.parent / "keiba_ai" / "experiments" / "preds" / "m012_full.pkl"}
for r in ("高知", "佐賀", "東海", "金沢", "北海道", "岩手", "南関東"):
    SRC[r] = ROOT / "experiments" / r / "preds" / "m012_full.pkl"
START, END = "2021-01", "2026-10"
RULES = list(itertools.product([1.1, 1.2, 1.3], [0.0, 0.10], [20.0, 50.0, 1e9], [0.0, 10.0]))


def rname(r):
    ev, p, hi, lo = r
    return f"期待値{ev}以上" + ("・勝率10%以上" if p else "") + (f"・{int(lo)}倍以上" if lo else "") + (f"・{int(hi)}倍未満" if hi < 1e8 else "")


fs = []
for reg, path in SRC.items():
    if not path.exists(): continue
    d = pd.read_pickle(path); d = d[(d["res_win_odds"] > 0) & (d["date"].astype(str) < "2026-11-01")].copy()
    d["race_id"] = reg + d["race_id"].astype(str)
    d["unit"] = "兵庫（園田・姫路）" if reg == "兵庫" else d["race_id"].str[len(reg) + 4:len(reg) + 6].map(TR)
    d["p"] = d["p"] / d.groupby("race_id")["p"].transform("sum"); d["q"] = (1 / d["res_win_odds"]) / (1 / d["res_win_odds"]).groupby(d["race_id"]).transform("sum")
    d["y"] = (d["res_finish"] == 1).astype(int); d["ev"] = d["p"] * d["res_win_odds"]; d["month"] = d["date"].astype(str).str[:7]
    fs.append(d[["race_id", "unit", "month", "res_win_odds", "p", "q", "y", "ev"]])
d = pd.concat(fs, ignore_index=True); units = sorted(d["unit"].unique()); months = sorted(d["month"].unique())
print("場:", units, " 月:", months[0], "〜", months[-1])
mi = {m: i for i, m in enumerate(months)}; ui = {u: i for i, u in enumerate(units)}
# 候補ごと・場ごと・月ごとの 点数 / 払戻の合計 / 払戻の2乗の合計 / 的中 / 市場の見込み
S = np.zeros((len(RULES), len(units), len(months), 5))
for k, (ev, p, hi, lo) in enumerate(RULES):
    c = d[(d.ev >= ev) & (d.p >= p) & (d.res_win_odds < hi) & (d.res_win_odds >= lo)]
    pk = c.loc[c.groupby("race_id")["ev"].idxmax()]; ret = pk.y * pk.res_win_odds
    g = pd.DataFrame({"u": pk.unit.map(ui).values, "m": pk.month.map(mi).values, "n": 1, "r": ret.values, "r2": (ret ** 2).values, "h": pk.y.values, "q": pk.q.values}).groupby(["u", "m"]).sum()
    S[k, g.index.get_level_values(0), g.index.get_level_values(1)] = g[["n", "r", "r2", "h", "q"]].values
# 本命ルール（固定、参考）: レースの中で期待値が一番高い1頭を先に決め、その馬が期待値1.2以上かつ50倍未満なら買う（36通りの候補には入れない）
top = d.loc[d.groupby("race_id")["ev"].idxmax()]; pk = top[(top.ev >= 1.2) & (top.res_win_odds < 50)]; ret = pk.y * pk.res_win_odds
g = pd.DataFrame({"u": pk.unit.map(ui).values, "m": pk.month.map(mi).values, "n": 1, "r": ret.values, "r2": (ret ** 2).values, "h": pk.y.values, "q": pk.q.values}).groupby(["u", "m"]).sum()
SH = np.zeros((len(units), len(months), 5)); SH[g.index.get_level_values(0), g.index.get_level_values(1)] = g[["n", "r", "r2", "h", "q"]].values
KB = RULES.index((1.1, 0.10, 1e9, 0.0)); K3 = RULES.index((1.2, 0.0, 20.0, 10.0))


def lower(a):   # a[..., 5] → 回収率の95%区間の下の端（点数100未満は −∞）
    n, r, r2 = a[..., 0], a[..., 1], a[..., 2]
    with np.errstate(all="ignore"):
        mean = r / n; sd = np.sqrt(np.maximum(r2 / n - mean ** 2, 0)); lo = mean - 1.96 * sd / np.sqrt(n)
    return np.where(n >= 100, lo, -np.inf), n


def choose(a):
    lo, n = lower(a)
    if not np.isfinite(lo).any(): return -1
    best = lo.max(); cand = np.flatnonzero(lo >= best - 1e-12)
    return int(cand[np.argmax(n[cand])])


acc = {(s, u): np.zeros(5) for s in ("共通系", "場ごと系", "買い方B（固定）", "ルール③（固定）", "本命ルール（固定）") for u in units}
picked = {"共通系": [], "場ごと系": []}
for m in months:
    if not (START <= m <= END): continue
    i = mi[m]; past = S[:, :, i - 12:i].sum(2)          # 候補 × 場 × 5
    kc = choose(past.sum(1)); picked["共通系"].append(kc)
    for u in units:
        j = ui[u]
        if kc >= 0: acc[("共通系", u)] += S[kc, j, i]
        ku = choose(past[:, j]) if past[KB, j, 0] >= 600 else kc
        picked["場ごと系"].append((u, ku))
        if ku >= 0: acc[("場ごと系", u)] += S[ku, j, i]
        acc[("買い方B（固定）", u)] += S[KB, j, i]; acc[("ルール③（固定）", u)] += S[K3, j, i]; acc[("本命ルール（固定）", u)] += SH[j, i]
rows = []
for s in ("共通系", "場ごと系", "買い方B（固定）", "ルール③（固定）", "本命ルール（固定）"):
    for u in units + ["全部の場"]:
        a = sum(acc[(s, x)] for x in units) if u == "全部の場" else acc[(s, u)]; n = a[0]
        if n == 0: continue
        mean = a[1] / n; sd = np.sqrt(max(a[2] / n - mean ** 2, 0)); h = 1.96 * sd / np.sqrt(n)
        rows.append({"系統": s, "場": u, "点数": int(n), "的中": int(a[3]), "回収率": round(mean * 100, 1), "回収率_下の端": round((mean - h) * 100, 1),
                     "回収率_上の端": round((mean + h) * 100, 1), "的中倍率": round(a[3] / a[4], 3)})
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(f"期間 {START}〜{END}"); print(t.to_string(index=False))
print("\n共通系が選んだ線（月の数）:"); print(pd.Series([rname(RULES[k]) if k >= 0 else "買わない" for k in picked["共通系"]]).value_counts().to_string())
pu = pd.DataFrame([(u, rname(RULES[k]) if k >= 0 else "買わない") for u, k in picked["場ごと系"]], columns=["場", "線"])
print("\n場ごと系が選んだ線（月の数、上位）:"); print(pu.groupby("場")["線"].value_counts().groupby(level=0).head(4).to_string())
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
