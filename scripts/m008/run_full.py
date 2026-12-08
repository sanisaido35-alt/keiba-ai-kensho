"""arena.py のモデルを、データの最後の日まで月ごとに回す（2026-12-08）。
  arena.py の run は 2025-11-19 で止まる作りなので、その区切りをデータの最後の翌日に動かすだけ。
  学習は毎月「その月より前のデータだけ」、勝率の強さも「その月より前の月の予想だけ」で選ぶ（arena.py の run_model そのまま）。
  台帳（ledger）には書かない。出力は experiments/preds/<名前>_full.pkl。
使い方: KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01 python scripts/run_full.py m012
"""
import sys
from datetime import date, timedelta
sys.path.insert(0, "scripts")
import config, arena
name = sys.argv[1]
d = arena.load_data()
last = date.fromisoformat(str(d["date"].max())[:10])
config.HOLDOUT_START = str(last + timedelta(days=1))
print(f"{name}: {config.VALID_START} 〜 {last} を月ごとに予想", flush=True)
p = arena.run_model(name, d)
p.to_pickle(arena.PREDS / f"{name}_full.pkl")
print("done", len(p), p["date"].min(), p["date"].max(), flush=True)
