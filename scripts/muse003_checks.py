"""Museの答え（相談/002）のうち、手元の予想だけですぐ測れる検証（2026-12-07）。
lin03all（倍率すべて1、月ごとに過去だけで学習）。オッズは期待値と買う条件にだけ使う。
出力: reports/兵庫全/muse003/*.csv
"""
import os, sys, sqlite3
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全"); os.environ.setdefault("LIN_EVAL_START", "2006-01-01")
sys.path.insert(0, "scripts"); import region
from lin_search import Track, TRACKS
OUT = "reports/兵庫全/muse003/"
z = pd.read_pickle(region.DATA / "lin03all_contrib.pkl"); meta, C = z["meta"], z["C"].astype(float)
ok = (meta["res_win_odds"] > 0).to_numpy(); meta, C = meta[ok].reset_index(drop=True), C[ok]
con = sqlite3.connect(r"C:/Users/TAKUJI/Documents/keiba_ai/data/keiba_all.db")
race = pd.read_sql("select race_id, class, age_cond, distance, n_horses from race", con)
race["クラス不明"] = ~race["class"].fillna("").str.match(r"^[A-F]\d{0,2}$")
frames = []
for code, name in TRACKS.items():
    m = (meta["race_id"].astype(str).str[4:6] == code).to_numpy(); tr = Track(meta[m], C[m])
    p = tr.probs(tr.C @ np.ones(C.shape[1]))
    d = tr.meta[["race_id", "date"]].copy(); d["場"] = name
    d["p"], d["q"], d["odds"], d["y"], d["ev_ok"] = p, tr.q, tr.odds, tr.y, tr.evalrow
    frames.append(d)
a = pd.concat(frames, ignore_index=True); a = a[a["ev_ok"]].copy()
a["race_id"] = a["race_id"].astype(str); race["race_id"] = race["race_id"].astype(str)
a = a.merge(race[["race_id", "クラス不明", "distance"]], on="race_id", how="left")
a["年"] = a["date"].astype(str).str[:4]; a["月"] = a["date"].astype(str).str[:7]
a["人気"] = a.groupby("race_id")["odds"].rank(method="first")
a["帯"] = pd.cut(a["人気"], [0, 3, 6, 99], labels=["1〜3番人気", "4〜6番人気", "7番人気以下"])
a["ev"] = a["p"] * a["odds"]

def pick(df, cond, evcol="ev"):
    b = df[cond]; return b[b[evcol] == b.groupby("race_id")[evcol].transform("max")]
def stat(g):
    n = len(g); h = g["y"].sum()
    return pd.Series({"点数": n, "的中": int(h), "回収率": round((g["y"] * g["odds"]).sum() / max(n, 1) * 100, 1), "的中倍率": round(h / max(g["q"].sum(), 1e-9), 3)})
RULES = {"B": lambda d, e="ev": (d[e] >= 1.1) & (d["p"] >= 0.10), "③": lambda d, e="ev": (d["odds"] >= 10) & (d["odds"] < 20) & (d[e] >= 1.2)}

# 1) 人気帯別: 帯ごとの「実際の勝ち数 ÷ AIの見込み」「÷ 市場の見込み」を年ごとに（園田）
s = a[a["場"] == "園田"].groupby(["年", "帯"], observed=True).agg(頭数=("y", "size"), 勝ち=("y", "sum"), AIの見込み=("p", "sum"), 市場の見込み=("q", "sum")).reset_index()
s["勝ち÷AI"] = (s["勝ち"] / s["AIの見込み"]).round(3); s["勝ち÷市場"] = (s["勝ち"] / s["市場の見込み"]).round(3)
s.round(1).to_csv(OUT + "1_人気帯別_年ごと_園田.csv", index=False, encoding="utf-8-sig")
# 1b) 勝ち馬の対数尤度差（AI−市場）を、勝ち馬の人気帯別・年ごと
w = a[(a["y"] == 1) & (a["場"] == "園田")].copy(); w["差"] = np.log(w["p"]) - np.log(w["q"])
w.groupby(["年", "帯"], observed=True)["差"].agg(["size", "mean"]).round(3).reset_index().rename(columns={"size": "勝ち馬の数", "mean": "対数尤度差(AI−市場)"}).to_csv(OUT + "1b_勝ち馬の対数尤度差_帯別_園田.csv", index=False, encoding="utf-8-sig")

# 2) 月ごとの対数尤度差と傾き（園田）: 〜2018 / 2019-01〜2022-09 / 2022-10〜
mm = w.groupby("月")["差"].mean().reset_index(); mm["t"] = np.arange(len(mm))
rows = []
for lab, lo, hi in [("2006-03〜2018-12", "2006-01", "2018-12"), ("2019-01〜2022-09", "2019-01", "2022-09"), ("2022-10〜2026-10", "2022-10", "2026-12")]:
    g = mm[(mm["月"] >= lo) & (mm["月"] <= hi)]; k = np.polyfit(g["t"], g["差"], 1)
    gb = pick(a[(a["場"] == "園田") & (a["月"] >= lo) & (a["月"] <= hi)], RULES["B"])
    rows.append({"期間": lab, "月数": len(g), "対数尤度差の平均": round(g["差"].mean(), 4), "傾き(1年あたり)": round(k[0] * 12, 4), **{"買い方B_" + i: v for i, v in stat(gb).items()}})
pd.DataFrame(rows).to_csv(OUT + "2_期間別の傾き_園田.csv", index=False, encoding="utf-8-sig")
mm.drop(columns="t").round(4).to_csv(OUT + "2b_月ごとの対数尤度差_園田.csv", index=False, encoding="utf-8-sig")

# 3) クラス不明を除く／園田・1230〜1700mだけ、で買い方B・③を期間別に
a["期"] = np.where(a["年"] < "2013", "2006〜2012", np.where(a["年"] < "2019", "2013〜2018", "2019〜2026"))
rows = []
for sub, cond in [("全部", a["場"] == "園田"), ("クラス不明を除く", (a["場"] == "園田") & ~a["クラス不明"].fillna(True)), ("クラス不明だけ", (a["場"] == "園田") & a["クラス不明"].fillna(True)), ("1230〜1700mだけ", (a["場"] == "園田") & a["distance"].between(1230, 1700))]:
    d = a[cond]
    for rn, rf in RULES.items():
        r = pick(d, rf(d)).groupby("期").apply(stat).reset_index(); r.insert(0, "買い方", rn); r.insert(0, "対象", sub); rows.append(r)
pd.concat(rows).to_csv(OUT + "3_部分集合_園田.csv", index=False, encoding="utf-8-sig")
a.groupby("年")["クラス不明"].agg(lambda s: round(s.fillna(True).groupby(a.loc[s.index, "race_id"]).first().mean(), 3)).reset_index().to_csv(OUT + "3b_クラス不明の割合.csv", index=False, encoding="utf-8-sig")

# 4) オッズを下げたとき（買う判断も払戻も下げたオッズで）
rows = []
for k in [1.0, 0.95, 0.90]:
    d = a[a["場"] == "園田"].copy(); d["odds_k"] = d["odds"] * k; d["ev_k"] = d["p"] * d["odds_k"]
    for rn in RULES:
        cond = ((d["ev_k"] >= 1.1) & (d["p"] >= 0.10)) if rn == "B" else ((d["odds_k"] >= 10) & (d["odds_k"] < 20) & (d["ev_k"] >= 1.2))
        b = pick(d, cond, "ev_k")
        for lab, sel in [("2006〜2018", b["年"] < "2019"), ("2019〜2026", b["年"] >= "2019")]:
            g = b[sel]; rows.append({"オッズ": f"×{k}", "買い方": rn, "期間": lab, "点数": len(g), "回収率": round((g["y"] * g["odds_k"]).sum() / max(len(g), 1) * 100, 1)})
pd.DataFrame(rows).to_csv(OUT + "4_オッズを下げたとき_園田.csv", index=False, encoding="utf-8-sig")

# 5) 回収率の幅（開催日ごとにまとめて並べ直す。乱数は固定=再現できる。モデルには関係しない）
rng = np.random.default_rng(0); rows = []
for rn, rf in RULES.items():
    b = pick(a[a["場"] == "園田"], rf(a[a["場"] == "園田"]))
    for lab, sel in [("2006〜2018", b["年"] < "2019"), ("2019〜2026", b["年"] >= "2019")] + [(y, b["年"] == y) for y in ["2022", "2023", "2024", "2025", "2026"]]:
        g = b[sel]; day = g.groupby("date").agg(n=("y", "size"), pay=("y", lambda s: (s * g.loc[s.index, "odds"]).sum()))
        idx = rng.integers(0, len(day), (2000, len(day))); roi = day["pay"].to_numpy()[idx].sum(1) / day["n"].to_numpy()[idx].sum(1) * 100
        top = (g["y"] * g["odds"]).nlargest(5).sum() / max((g["y"] * g["odds"]).sum(), 1e-9)
        rows.append({"買い方": rn, "期間": lab, "点数": len(g), "回収率": round((g["y"] * g["odds"]).sum() / len(g) * 100, 1), "95%の幅_下": round(np.percentile(roi, 2.5), 1), "95%の幅_上": round(np.percentile(roi, 97.5), 1), "払戻の上位5本が占める割合": round(top, 3)})
pd.DataFrame(rows).to_csv(OUT + "5_回収率の幅_園田.csv", index=False, encoding="utf-8-sig")

# 6) 欠けの割合と姫路のレース数（年ごと）
run = pd.read_sql("select substr(race_id,1,4) 年, substr(race_id,5,2) 場, count(*) 頭数, avg(res_last3f is null) 上がり3Fなし, avg(res_corners is null or res_corners='[]') 通過順位なし, avg(res_win_odds is null) 単勝オッズなし from run where res_status='完走' group by 1,2", con)
run["場"] = run["場"].map(TRACKS); rc = pd.read_sql("select substr(race_id,1,4) 年, substr(race_id,5,2) 場, count(*) レース数 from race group by 1,2", con); rc["場"] = rc["場"].map(TRACKS)
run.merge(rc, on=["年", "場"]).round(3).to_csv(OUT + "6_欠けの割合とレース数.csv", index=False, encoding="utf-8-sig")
for f in sorted(os.listdir(OUT)):
    print("=====", f); print(pd.read_csv(OUT + f, encoding="utf-8-sig").to_string(max_rows=70))
