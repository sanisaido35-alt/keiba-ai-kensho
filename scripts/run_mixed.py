"""全場を混ぜて学習する v1（2026-12-09、Muse 054 §2①・056 §3）。
  地区ごとに作った特徴量（data/<地区>/dataset.pkl）をそのまま縦に積み、場の通し番号 track_id を1列足して、1つのモデルで学習する。
    track_id = race_id の5〜6文字目（30門別 35盛岡 36水沢 42浦和 43船橋 44大井 45川崎 46金沢 47笠松 48名古屋 50園田 51姫路 54高知 55佐賀）。
               名古屋は2022年4月の弥富への移転後を別の場（48b）にする（region.py の扱いと同じ）。LightGBMには「種類」として渡す（大小の意味を持たせない）。
    is_himeji（地区の中だけの場の番号）は外す。園田・高知・大井が同じ0になるため。
  学習は毎月「その月より前の、全部の場のレース」だけ。勝率の強さ（温度）は地区ごとに、その月より前の月の予想だけで選ぶ（arena.py の walk_choose そのまま）。
  オッズ・人気は勝率に使わない（arena.model_features の検査を通す）。ランダムな間引きは、指定したモデルの設定のまま。
  出力: experiments/mixed/preds/<モデル>_mix_<地区>.pkl（m012_full.pkl と同じ形。地区ごとに分けて保存）
使い方: KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01 python scripts/run_mixed.py m008_10y_s1 兵庫 高知 佐賀 …
        MIX_MONTHS=2 を付けると最初の2か月だけ（動作確認用）
"""
import sys, os, json
from datetime import date, timedelta
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import config, arena
ROOT = Path(__file__).resolve().parent.parent
name, regs = sys.argv[1], sys.argv[2:]
cfg = json.loads((ROOT.parent / "keiba_ai" / "experiments" / "models" / f"{name}.json").read_text(encoding="utf-8"))
parts = []
for r in regs:
    d = pd.read_pickle(ROOT / "data" / r / "dataset.pkl"); d = d[d["date"] >= config.TRAIN_START].copy(); d["region"] = r
    f64 = d.select_dtypes("float64").columns; d[f64] = d[f64].astype("float32"); parts.append(d); print(r, len(d), d["date"].max(), flush=True)
d = pd.concat(parts, ignore_index=True); del parts
assert not d.duplicated(["race_id", "horse_id"]).any(), "同じレースの同じ馬が2地区に入っている"
d["y_win"] = (d["res_finish"] == 1).astype(int); d["y_rel"] = np.select([d["res_finish"] == 1, d["res_finish"] == 2, d["res_finish"] == 3], [3, 2, 1], 0)
t = d["race_id"].astype(str).str[4:6]; t = t.where(~((t == "48") & (d["date"] >= "2022-04-01")), "48b")
d["track_id"] = pd.Categorical(t, categories=sorted(t.unique()))
feats = [c for c in arena.model_features(d, cfg["groups"]) if c != "is_himeji"] + ["track_id"]
last = min(d[d.region == r]["date"].max() for r in regs)     # 全部の地区がそろっている最後の日まで
months = pd.period_range(config.VALID_START[:7], last[:7], freq="M")
if os.environ.get("MIX_MONTHS"): months = months[:int(os.environ["MIX_MONTHS"])]
print(f"{name} 混ぜた学習: {len(regs)}地区 {len(d)}行 特徴量{len(feats)}列 場{d['track_id'].nunique()}種 {months[0]}〜{months[-1]}", flush=True)
outs = []
for m in months:
    lo, hi = str(m.start_time.date()), str((m + 1).start_time.date())
    test = d[(d["date"] >= lo) & (d["date"] < hi)]
    if test.empty: continue
    raw, _ = arena.fit_predict(cfg, d[d["date"] < lo], test, feats)
    o = test[["race_id", "horse_id", "date", "res_finish", "res_ninki", "res_win_odds", "y_win", "region"]].copy(); o["raw"] = raw
    if cfg.get("ensemble"): o["ens_mean"], o["ens_std"] = arena.LAST_ENS["mean"], arena.LAST_ENS["std"]
    outs.append(o); print(m, len(test), flush=True)
p = pd.concat(outs, ignore_index=True).dropna(subset=["res_win_odds"]); p["month"] = p["date"].str[:7]
out = ROOT / "experiments" / "mixed" / "preds"; out.mkdir(parents=True, exist_ok=True)
for r in regs:
    q = p[p.region == r].reset_index(drop=True)
    q["p_raw"] = arena.norm(q["raw"], q["race_id"])
    temps = arena.walk_choose(q, lambda x, t: arena.power_norm(x["p_raw"], x["race_id"], t), arena.TEMPS, "p")
    q["p"] = q["p"].fillna(q["p_raw"]); q.attrs["temps"] = temps
    q.to_pickle(out / f"{name}_mix_{r}.pkl"); print(r, "保存", len(q), flush=True)
print("done", len(p), p["date"].min(), p["date"].max(), flush=True)
