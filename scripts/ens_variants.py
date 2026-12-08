"""合議の作り方を、学習し直さずに比べる（2026-12-08、Muse 032 §2.2 d）。
  m012 の予想に保存してある「5体の点数の平均（ens_mean）とばらつき（ens_std）」から、
  点数 = 平均 − k×ばらつき を k=0, 0.5, 1, 1.5, 2 で作り直す。k=1 が m012 そのもの、k=0 が「平均だけ」。
  勝率への直し方は arena.py と同じ（レース内で合計1 → その月より前の月だけで強さを選ぶ → 区分ごとの補正）。
  別に、種だけ変えた m008_10y の5回（s1〜s5、間引き8割）の点数の平均でも同じことをする（seedavg）。
  オッズは勝率に使っていない。出力は data/tmp_ens/*.pkl（馬ごとの予想なので置き場には上げない）。
使い方（keiba_ai で）: python ../keiba_ai_other/scripts/ens_variants.py
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import arena
OUT = Path("../keiba_ai_other/data/tmp_ens"); P = Path("experiments/preds")
cfg = json.loads(Path("experiments/models/m012.json").read_text(encoding="utf-8"))


def finish(p):
    p = p.copy()
    p["p_raw"] = arena.norm(p["raw"], p["race_id"])
    arena.walk_choose(p, lambda x, t: arena.power_norm(x["p_raw"], x["race_id"], t), arena.TEMPS, "p")
    p["p"] = p["p"].fillna(p["p_raw"]); p["p_temp"] = p["p"]
    if cfg.get("calib") == "segment":
        p["p"] = arena.segment_calibrate(p)
    return p


m = pd.read_pickle(P / "m012.pkl")
base = m[["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win", "month"]]
for k in (0, 0.5, 1, 1.5, 2):
    p = finish(base.assign(raw=np.exp(m["ens_mean"] - k * m["ens_std"])))
    if k == 1:
        print("k=1 と m012 の勝率の差の最大:", float((p["p"] - m["p"]).abs().max()))
    p.to_pickle(OUT / f"m012_k{k}.pkl")
ss = [pd.read_pickle(P / f"m008_10y_s{i}.pkl") for i in range(1, 6)]
assert all((s["race_id"].values == ss[0]["race_id"].values).all() and (s["horse_id"].values == ss[0]["horse_id"].values).all() for s in ss)
L = np.vstack([np.log(np.clip(s["raw"].values, 1e-9, None)) for s in ss])
b2 = ss[0][["race_id", "horse_id", "date", "res_finish", "res_win_odds", "y_win", "month"]]
for k in (0, 1):
    finish(b2.assign(raw=np.exp(L.mean(0) - k * L.std(0)))).to_pickle(OUT / f"seedavg_k{k}.pkl")
print("done")
