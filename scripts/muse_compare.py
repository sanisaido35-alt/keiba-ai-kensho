"""2つのモデル（contrib.pkl）を同じ物差しで比べる（2026-12-08）。倍率すべて1。園田・姫路別、期間別。
物差し: 勝ち馬の対数尤度（AI、AI−市場）、買い方B・ルール③の点数・回収率・的中倍率。
使い方: KEIBA_REGION=兵庫全 LIN_EVAL_START=2006-01-01 python scripts/muse_compare.py lin03all lin04all [出力CSV]
"""
import os, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全"); os.environ.setdefault("LIN_EVAL_START", "2006-01-01")
sys.path.insert(0, "scripts"); import region
from lin_search import Track, TRACKS
PER = [("2006〜2012", "2006", "2012"), ("2013〜2018", "2013", "2018"), ("2019〜2022", "2019", "2022"), ("2023〜2026", "2023", "2026")]
rows = []
for name in [x for x in sys.argv[1:] if not x.endswith(".csv")]:
    z = pd.read_pickle(region.DATA / f"{name}_contrib.pkl"); meta, C = z["meta"], z["C"].astype(float)
    ok = (meta["res_win_odds"] > 0).to_numpy(); meta, C = meta[ok].reset_index(drop=True), C[ok]
    dead = int((pd.DataFrame(C).groupby(meta["race_id"].to_numpy()).std().mean() < 1e-9).sum())
    for code, tn in TRACKS.items():
        m = (meta["race_id"].astype(str).str[4:6] == code).to_numpy(); tr = Track(meta[m], C[m])
        p = tr.probs(tr.C @ np.ones(C.shape[1])); ev = p * tr.odds; yr = tr.meta["date"].astype(str).str[:4].to_numpy()
        picks = {}
        for rn, cand in [("B", tr.evalrow & (ev >= 1.1) & (p >= 0.10)), ("③", tr.evalrow & (tr.odds >= 10) & (tr.odds < 20) & (ev >= 1.2))]:
            mx = np.maximum.reduceat(np.where(cand, ev, -1.0), tr.start); picks[rn] = cand & (ev == mx[tr.gid])
        for lab, lo, hi in PER:
            sel = (yr >= lo) & (yr <= hi); w = sel & (tr.y == 1) & tr.evalrow
            if w.sum() == 0: continue
            r = {"モデル": name, "効いていない特徴量": dead, "場": tn, "期間": lab, "レース数": int(w.sum()),
                 "AIの対数尤度": round(np.log(p[w]).mean(), 4), "AI−市場": round(np.log(p[w]).mean() - np.log(tr.q[w]).mean(), 4)}
            for rn, pk in picks.items():
                k = pk & sel; n = int(k.sum()); h = tr.y[k].sum()
                r.update({f"{rn}_点数": n, f"{rn}_回収率": round((tr.y * tr.odds)[k].sum() / max(n, 1) * 100, 1), f"{rn}_的中倍率": round(h / max(tr.q[k].sum(), 1e-9), 3)})
            rows.append(r)
d = pd.DataFrame(rows); out = [x for x in sys.argv[1:] if x.endswith(".csv")]
if out: d.to_csv(out[0], index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); print(d.sort_values(["場", "期間", "モデル"]).to_string(index=False))
