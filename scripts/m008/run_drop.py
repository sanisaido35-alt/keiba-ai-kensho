"""列を1つ外したモデルを、arena.py と同じ通り道で回す（2026-12-08、Muse 031 §2 の列抜きテスト）。
  arena.py の特徴量の一覧から指定の列を外すだけ。期間・学習・勝率の直し方は arena.py の run そのまま（〜2025-11-19）。
  台帳（ledger）には書かない。出力は experiments/preds/<名前>_drop_<列>.pkl。
  --importance をつけると、学習はせず、1体（m008_10y の設定）を 2025-11-19 までの全データで1回学習して、列の効き（gain の割合）の下位を出す。
使い方: KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01 python scripts/run_drop.py m012 <外す列>
"""
import sys, json
sys.path.insert(0, "scripts")
import pandas as pd
import config, arena
name = sys.argv[1]
d = arena.load_data()
if "--importance" in sys.argv:
    cfg = json.loads((arena.MODELS / "m008_10y.json").read_text(encoding="utf-8"))
    feats = arena.model_features(d, cfg["groups"])
    tr = d[d["date"] < config.HOLDOUT_START]
    _, model = arena.fit_predict(cfg, tr, tr.head(100), feats)
    g = pd.Series(model.feature_importance("gain"), index=feats); s = pd.Series(model.feature_importance("split"), index=feats)
    t = pd.DataFrame({"gain割合%": (g / g.sum() * 100).round(4), "分かれ目の数": s}).sort_values("gain割合%")
    print(len(feats), "列"); print(t.head(15).to_string()); print(t.tail(5).to_string())
    sys.exit()
col = sys.argv[2]
orig = arena.model_features
def without(dd, groups):
    cols = orig(dd, groups); assert col in cols, f"{col} は特徴量にない"
    return [c for c in cols if c != col]
arena.model_features = without
print(f"{name} から {col} を外して回す", flush=True)
p = arena.run_model(name, d)
print("特徴量の数", p.attrs["n_features"], flush=True)
p.to_pickle(arena.PREDS / f"{name}_drop_{col}.pkl")
print("done", len(p), p["date"].min(), p["date"].max(), flush=True)
