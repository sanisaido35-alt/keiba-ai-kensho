"""lin_bins.py が contrib.pkl を保存した後に落ちたとき、予想ファイルと効きの表を contrib.pkl から作り直す（2026-12-01）。
形（段ごとの点）は contrib に残っていないので空欄。倍率探しが使う「配分%」（点のばらつき）は lin_bins と同じ計算。
使い方: KEIBA_REGION=兵庫全 python scripts/lin_finish.py lin03all
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import region  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REG = os.environ["KEIBA_REGION"]
PREDS, REP = ROOT / "experiments" / REG / "preds", ROOT / "reports" / REG


def main():
    name = sys.argv[1]
    z = pd.read_pickle(region.DATA / f"{name}_contrib.pkl")
    meta, C, feats = z["meta"], z["C"].astype(float), z["feats"]
    PREDS.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    p = meta.dropna(subset=["res_win_odds"])
    p = p[p["res_win_odds"] > 0].copy()
    p["p_mkt"] = (1 / p["res_win_odds"]) / (1 / p["res_win_odds"]).groupby(p["race_id"]).transform("sum")
    p["p_raw"] = p["p_blend"] = p["p"]
    p[p["date"] < config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{name}.pkl")
    p[p["date"] >= config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{name}_final.pkl")
    try:
        from make_haibun_table import DESC
    except Exception:
        DESC = {}
    sd = C.std(axis=0)
    rows = [{"特徴量": c, "説明": DESC.get(c, ""), "効き（点のばらつき）": round(float(sd[j]), 4),
             "配分%": round(100 * float(sd[j] / sd.sum()), 2), "形（段ごとの点）": "", "倍率": 1.0}
            for j, c in enumerate(feats)]
    pd.DataFrame(rows).sort_values("配分%", ascending=False).to_csv(REP / f"{name}_weights.csv", index=False, encoding="utf-8-sig")
    print(f"{name}: 予想 {len(p)}行 / 効きの表 {len(rows)}特徴量 → {PREDS} / {REP}")


if __name__ == "__main__":
    main()
