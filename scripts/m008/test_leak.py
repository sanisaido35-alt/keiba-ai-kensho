"""リーク検査: 特徴量に「未来の情報」や「そのレース自体の結果」が混ざっていないかを自動で確かめる。

やり方:
    ランダムに選んだ日 D について、
      A) 全期間のデータで特徴量を作る
      B) D より後のデータを消し、D当日のレース結果（res_列）も消したデータで特徴量を作る
    D のレースの特徴量が A と B で完全に一致すれば、Dの時点で知り得た情報だけで作れている。
    1つでもズレたら、その特徴量はリークしている。

使い方:
    .venv\\Scripts\\python.exe scripts\\test_leak.py --db data\\keiba.db --days 30
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, feature_columns, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(Path(__file__).resolve().parent.parent / "data" / "keiba.db"))
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    race, run = load(args.db)
    full = build_features(race, run)
    cols = feature_columns(full)
    dates = sorted(race["date"].unique())
    rng = np.random.default_rng(args.seed)
    picked = sorted(rng.choice(dates[1:], size=min(args.days, len(dates) - 1), replace=False))

    bad: dict[str, int] = {}
    for d in picked:
        r2 = race[race["date"] <= d].copy()
        u2 = run[run["date"] <= d].copy()
        today_r, today_u = r2["date"] == d, u2["date"] == d
        r2.loc[today_r, [c for c in r2.columns if c.startswith("res_")]] = np.nan
        u2.loc[today_u, [c for c in u2.columns if c.startswith("res_")]] = np.nan
        part = build_features(r2, u2)
        a = full[full["date"] == d].set_index(["race_id", "horse_id"])[cols].sort_index()
        b = part[part["date"] == d].set_index(["race_id", "horse_id"])[cols].sort_index()
        if not a.index.equals(b.index):
            bad["(出走馬の行が一致しない)"] = bad.get("(出走馬の行が一致しない)", 0) + 1
            continue
        for c in cols:
            x, y = a[c].astype(float), b[c].astype(float)
            same = np.isclose(x, y, equal_nan=True)
            if not same.all():
                bad[c] = bad.get(c, 0) + 1

    print(f"検査した日: {len(picked)}日 / 特徴量: {len(cols)}個")
    if bad:
        print("リークあり:")
        for c, n in sorted(bad.items(), key=lambda x: -x[1]):
            print(f"  {c}: {n}日でズレ")
        sys.exit(1)
    print("リークなし: すべての特徴量が、その日の時点の情報だけで作られている")


if __name__ == "__main__":
    main()
