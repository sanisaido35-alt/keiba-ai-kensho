"""倍率も「その年より前の結果だけ」で選ぶ（2026-11-29 ユーザー「2026年1月は2025年12月までのデータで、というふうにすればいい」）。

  Y年の買い目 = 2019-03〜(Y−1)年12月 のレース結果だけで探した倍率で出す（Y年のレース結果は倍率選びに一度も使わない）。
  探し方は lin_search.py と同じ（全部1から、段階1・段階2、ルール③の回収率）。土台（形）は lin03_l0.001（これも月ごとに過去だけで学習済み）。
  → 2020〜2026年の成績は全部「見ていないレース」での成績になる。
出力: reports/兵庫/lin_walk_年ごと.csv、reports/兵庫/lin_walk_倍率_<場>.csv（年ごとに選んだ倍率）、logs/lin_walk.log
"""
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

NAME = os.environ.get("LIN_NAME", "lin03_l0.001")
YEARS = [str(y) for y in range(int(os.environ.get("LIN_WALK_FROM", "2020")), 2027)]


def stats(tr, pick):
    n = int(pick.sum())
    h = float(tr.y[pick].sum())
    return {"点数": n, "的中": int(h), "回収率": round(float((tr.y * tr.odds)[pick].sum() / max(n, 1) * 100), 1),
            "市場の見込み": round(float(tr.q[pick].sum()), 1), "的中倍率": round(h / max(tr.q[pick].sum(), 1e-9), 3)}


def main():
    z = pd.read_pickle(region.DATA / f"{NAME}_contrib.pkl")
    meta, C, feats = z["meta"], z["C"].astype(float), z["feats"]
    ok = meta["res_win_odds"].notna() & (meta["res_win_odds"] > 0)
    meta, C = meta[ok].reset_index(drop=True), C[ok.to_numpy()]
    w = pd.read_csv(REP / f"{NAME}_weights.csv", encoding="utf-8-sig").set_index("特徴量")
    order = [feats.index(f) for f in w.sort_values("配分%", ascending=False).index]
    rows, t0 = [], time.time()
    for code, name in TRACKS.items():
        m = meta["race_id"].astype(str).str[4:6] == code
        tr = Track(meta[m], C[m.to_numpy()])
        yr = tr.meta["date"].astype(str).str[:4].to_numpy()
        band_all = tr.band.copy()
        ones = np.ones(len(feats))
        _, _, pick1 = tr.score(ones)
        picks = np.zeros(len(yr), dtype=bool)
        mults = {}
        for y in YEARS:
            past = band_all & (yr < y)
            if past.sum() < 100:   # 過去の買い候補が少なすぎる年は倍率すべて1のまま
                mult = ones.copy()
                note = "過去が少ないので倍率すべて1"
            else:
                tr.band = past
                mult, _, best, n_eval = search(tr, feats, order, f"{name}・{y}年用（〜{int(y) - 1}年の結果で探す）", [], t0)
                note = f"{n_eval}通り試した。探した期間では {best['回収率']}%"
            tr.band = band_all
            _, _, pk = tr.score(mult)
            k = pk & (yr == y)
            picks |= k
            mults[y] = mult
            r1, r = stats(tr, pick1 & (yr == y)), stats(tr, k)
            row = {"場": name, "年": y, "倍率の選び方": note,
                   **{f"倍率すべて1_{a}": b for a, b in r1.items()}, **{f"過去だけで選んだ倍率_{a}": b for a, b in r.items()}}
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(REP / "lin_walk_年ごと.csv", index=False, encoding="utf-8-sig")
        ev = np.isin(yr, YEARS)
        r1, r = stats(tr, pick1 & ev), stats(tr, picks)
        rows.append({"場": name, "年": "2020〜2026 合計", "倍率の選び方": "",
                     **{f"倍率すべて1_{a}": b for a, b in r1.items()}, **{f"過去だけで選んだ倍率_{a}": b for a, b in r.items()}})
        print(rows[-1], flush=True)
        pd.DataFrame({"特徴量": feats, **{f"{y}年用": np.round(v, 3) for y, v in mults.items()}}).to_csv(
            REP / f"lin_walk_倍率_{name}.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(rows).to_csv(REP / "lin_walk_年ごと.csv", index=False, encoding="utf-8-sig")
    print(f"完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
