"""勝率の直し方を足すと良くなるかを、学習し直さずに見る（2026-12-09）。園田・姫路、m012_full.pkl、確定オッズ、2026年10月まで。
  足す補正 = arena.py の segment_calibrate: 「AIの勝率の高さ（8段）× 頭数（3段）」の区分ごとに、
  その月より前の月の実際の勝率に合わせて勝率を掛け直し、レースの中で合計1に直す。オッズ・人気は使わない。
使い方（keiba_ai で）: python ../keiba_ai_other/scripts/calib_test.py
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import arena
p = pd.read_pickle("experiments/preds/m012_full.pkl")
q = p.copy(); q["p"] = arena.segment_calibrate(q)
p.to_pickle("../keiba_ai_other/data/tmp_ens/cal_before.pkl"); q.to_pickle("../keiba_ai_other/data/tmp_ens/cal_after.pkl")
# AIの見込みに対して実際に当たった割合（勝率の段ごと、2019年〜）
for nm, d in (("補正なし", p), ("補正あり", q)):
    d = d[d.date < "2026-11-01"]; b = pd.cut(d.p, [0, .03, .06, .1, .15, .2, .3, .5, 1.01])
    g = d.groupby(b, observed=True).agg(n=("y_win", "size"), hit=("y_win", "sum"), ai=("p", "sum")); print(nm, (g.hit / g.ai).round(3).to_dict())
