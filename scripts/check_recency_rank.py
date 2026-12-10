"""順位学習に古さの重みが効くかの確認（2026-12-11、相談/078 §3の2）。良し悪しは判定しない。
  高知・1体（m008_10y_s1の設定）で、2025年6月の1か月を、重みなし（候補A）と半減期5年（候補C）で予想し、予想が違うことを確かめる。
  学習はその月より前のデータだけ。オッズは勝率に使わない（比べるのはAIの点数どうし）。
使い方: KEIBA_REGION=高知 KEIBA_TRAIN_START=2017-11-20 python scripts/check_recency_rank.py
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "scripts")
import arena
d = arena.load_data()
cfg = json.loads(open("../keiba_ai/experiments/models/m008_10y_s1.json", encoding="utf-8").read())
feats = arena.model_features(d, cfg["groups"])
test = d[(d.date >= "2025-06-01") & (d.date < "2025-07-01")]; train = d[d.date < "2025-06-01"]
age = (pd.to_datetime("2025-06-01") - pd.to_datetime(train.date)).dt.days / 365
print(f"学習 {len(train)}行 {train.date.min()}〜{train.date.max()} / 予想 {len(test)}行 / 半減期5年の重み 最小 {0.5**(age.max()/5):.3f} 最大 {0.5**(age.min()/5):.3f}")
out = {}
for nm, hl in (("A_重みなし", None), ("A_もう一度", None), ("C_半減期5年", 5)):
    c = {**cfg, **({"recency_hl": hl} if hl else {})}
    raw, _ = arena.fit_predict(c, train, test, feats)
    out[nm] = arena.norm(pd.Series(raw, index=test.index), test.race_id)
a, b = out["A_重みなし"], out["C_半減期5年"]
top = lambda p: p.groupby(test.race_id).idxmax()
print(f"重みなしを2回: 同じ予想か {np.allclose(a, out['A_もう一度'])}")
print(f"重みなし vs 半減期5年: 同じ予想か: {np.allclose(a, b)} / 勝率の差の平均 {np.abs(a - b).mean():.4f} 最大 {np.abs(a - b).max():.4f} / 相関 {np.corrcoef(a, b)[0,1]:.4f} / 1番手が同じレース {(top(a) == top(b)).mean():.1%}（{test.race_id.nunique()}レース）")
