"""m012 などに、別に作った特徴量の表を足して、データの最後の日まで月ごとに回す（2026-12-09、対戦レーティングの試行）。
  表は data/<表の名前>.pkl（キーは race_id, horse_id）。その表の列を全部、特徴量に足す。ほかは arena.py の run_model そのまま
  （学習は毎月その月より前だけ、勝率の強さもその月より前の月の予想だけで選ぶ）。区切りは run_full.py と同じくデータの最後の翌日。
  台帳（ledger）には書かない。出力は experiments/preds/<モデル>_<表の名前>_full.pkl。
使い方: KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01 python scripts/run_add.py m012 rating_elo
"""
import sys
from datetime import date, timedelta
sys.path.insert(0, "scripts")
import pandas as pd
import config, arena
name, tab = sys.argv[1], sys.argv[2]
t = pd.read_pickle(arena.ROOT / "data" / f"{tab}.pkl")
add = [c for c in t.columns if c not in ("race_id", "horse_id")]
assert not any(c.startswith(("y_", "res_", "p_", "raw_")) or "odds" in c or "ninki" in c for c in add)
d = arena.load_data()
n0 = len(d); d = d.merge(t, on=["race_id", "horse_id"], how="left", validate="one_to_one"); assert len(d) == n0
print("足す列:", add, " 欠け:", int(d[add[0]].isna().sum()), flush=True)
last = date.fromisoformat(str(d["date"].max())[:10]); config.HOLDOUT_START = str(last + timedelta(days=1))
orig = arena.model_features
arena.model_features = lambda dd, groups: orig(dd, groups) + add
p = arena.run_model(name, d)
print("特徴量の数", p.attrs["n_features"], "重要度の上位", p.attrs["importance"], flush=True)
p.to_pickle(arena.PREDS / f"{name}_{tab}_full.pkl")
print("done", len(p), p["date"].min(), p["date"].max(), flush=True)
