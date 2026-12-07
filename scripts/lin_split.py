"""倍率探しが過去の運に合わせていないかの確認（2026-11-29）。
前半（2019-03〜2022-12）だけで倍率を探し → 探していない後半（2023-01〜2026-10）で測る。逆も同じ。
探し方は lin_search.py と全く同じ（全部1から、段階1・段階2）。→ logs/lin_search.log / reports/兵庫/lin_split.csv"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KEIBA_REGION", "兵庫")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import region  # noqa: E402
from lin_search import REP, TRACKS, Track, search  # noqa: E402

NAME = "lin03_l0.001"
WIN = {"前半": ("2019-03-01", "2023-01-01"), "後半": ("2023-01-01", "2026-11-01")}


def main():
    z = pd.read_pickle(region.DATA / f"{NAME}_contrib.pkl")
    meta, C, feats = z["meta"], z["C"].astype(float), z["feats"]
    ok = meta["res_win_odds"].notna() & (meta["res_win_odds"] > 0)
    meta, C = meta[ok].reset_index(drop=True), C[ok.to_numpy()]
    w = pd.read_csv(REP / f"{NAME}_weights.csv", encoding="utf-8-sig").set_index("特徴量")
    order = [feats.index(f) for f in w.sort_values("配分%", ascending=False).index]
    rows, yrows, t0 = [], [], time.time()
    for code, name in TRACKS.items():
        m = meta["race_id"].astype(str).str[4:6] == code
        tr = Track(meta[m], C[m.to_numpy()])
        d = tr.meta["date"].astype(str).to_numpy()
        band_all = tr.band.copy()
        masks = {k: (d >= lo) & (d < hi) for k, (lo, hi) in WIN.items()}
        for fit, test in (("前半", "後半"), ("後半", "前半")):
            tr.band = band_all & masks[fit]
            mult, base_fit, best_fit, n_eval = search(tr, feats, order, f"{name}・{fit}で探す", [], t0)
            tr.band = band_all & masks[test]
            r_base, _, _ = tr.score(np.ones(len(feats)))
            r_best, _, pk = tr.score(mult)
            _, _, pk1 = tr.score(np.ones(len(feats)))
            yr = np.array([x[:4] for x in d])
            for y in sorted(set(yr[tr.band])):
                k, k1 = pk & (yr == y), pk1 & (yr == y)
                f_ = lambda kk: (int(kk.sum()), int(tr.y[kk].sum()), round(float((tr.y * tr.odds)[kk].sum() / max(kk.sum(), 1) * 100), 1),
                                 round(float(tr.y[kk].sum() / max(tr.q[kk].sum(), 1e-9)), 3))
                yrows.append({"場": name, "探した期間": fit, "測った年": y, "倍率すべて1(点数,的中,回収率,的中倍率)": f_(k1), "探した倍率(点数,的中,回収率,的中倍率)": f_(k)})
            row = {"場": name, "探した期間": fit, "測った期間": test, "試した数": n_eval,
                   "探した期間の回収率（土台→探した倍率）": f"{base_fit['回収率']}→{best_fit['回収率']}",
                   "測った期間 土台 回収率": r_base["回収率"], "測った期間 探した倍率 回収率": r_best["回収率"],
                   "測った期間 土台 的中倍率": r_base["的中倍率"], "測った期間 探した倍率 的中倍率": r_best["的中倍率"],
                   "測った期間 点数（土台/探した）": f"{r_base['点数']}/{r_best['点数']}"}
            rows.append(row)
            pd.DataFrame({"特徴量": feats, "倍率": np.round(mult, 4)}).to_csv(REP / f"lin_split_倍率_{name}_{fit}で探した.csv", index=False, encoding="utf-8-sig")
            print(row, flush=True)
            tr.band = band_all
    pd.DataFrame(rows).to_csv(REP / "lin_split.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yrows).to_csv(REP / "lin_split_年ごと.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(yrows).to_string(index=False), flush=True)
    print(f"完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
