"""Museの式（相談/008 §1）: 先行争いの積 x_pace_duel（2026-12-08）。掛け合わせの最後の1回。
  x_pace_duel = 自分の前に行く強さ × （同じレースの、ほかの先行馬の前に行く強さの合計）
  前に行く強さ = 1 − mean3_pos_first_ratio（過去3走の最初のコーナー位置÷頭数の平均。0に近いほど前なので、1から引いて「大きいほど前」に直す）
  先行馬 = mean3_pos_first_ratio が 0.2 以下（g3、pace_n_front と同じ基準）
  自分が先行馬でないときは 0。自分の過去の位置が分からないときは空欄（値なし）。
使うのは過去の走りだけ（発走前に分かる）。オッズ・人気は使わない。
出力: data/兵庫全/dataset_x.pkl に列を足す、reports/兵庫全/feats_duel.json（元の89個＋この1個）
"""
import json, os, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全")
sys.path.insert(0, "scripts"); import region
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_pickle(region.DATA / "dataset_x.pkl")
base = json.load(open(os.path.join(ROOT, "reports", "兵庫", "m026_features.json"), encoding="utf-8"))
r = d["mean3_pos_first_ratio"].astype(float)
front = (r <= 0.2)
s = (1 - r).where(front, 0.0).fillna(0.0)            # 先行馬だけ強さを持つ
tot = s.groupby(d["race_id"]).transform("sum")       # レースの先行馬の強さの合計
x = (s * (tot - s)).where(r.notna())                 # 自分を除いた合計との積。先行馬でなければ 0
d["x_pace_duel"] = x.astype(float)
json.dump(base + ["x_pace_duel"], open(os.path.join(ROOT, "reports", "兵庫全", "feats_duel.json"), "w", encoding="utf-8"), ensure_ascii=False)
d.to_pickle(region.DATA / "dataset_x.pkl")
v = d["x_pace_duel"]
print("値がある割合", round(float(v.notna().mean()), 3), "0の割合", round(float((v == 0).mean()), 3),
      "0より大きい割合", round(float((v > 0).mean()), 3))
print(v[v > 0].describe().round(3).to_string())
print("年ごとの0より大きい割合", (v > 0).groupby(d["date"].astype(str).str[:4]).mean().round(3).iloc[::4].to_dict())
