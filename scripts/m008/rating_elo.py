"""対戦レーティング（Elo、馬だけ、着順だけ）の表を作る（2026-12-09、Muse 032 §1 の設計どおり）。
  ・全馬 1500 から。P(iがjより先) = 1/(1+10^(-(r_i-r_j)/400))。
  ・1レースごとに 予想E = 相手全頭への P の平均、実際S = 相手全頭への「先1・同着0.5・後0」の平均。
    r ← r + K×(S−E)。K は走った回数で 10走未満32 / 10〜49走24 / 50走以上16。1レースの動きは±40まで。
  ・完走した馬だけで比べる。中止・失格・取消・除外の馬は、そのレースでは動かさない（回数も増やさない）。
  ・日を単位に更新する: その日の全レースの発走前の値を先に記録し、その日が終わってからまとめて更新する。
    → ある日の特徴量は、その日より前の日のレースだけで決まる。
  ・オッズ・人気は使わない。使う列は race_id / horse_id / date / status / res_status / res_finish だけ。
  出す列（発走前の値。出走する馬＝取消・除外を除く馬につける）:
    rating / rating_rank（出走馬の中の順位の百分率、1に近いほど上）/ rating_vs_mean / rating_vs_max /
    rating_trend3（今の値 − 3走前の発走前の値）/ rating_n（これまでに完走した回数）
使い方: python scripts/rating_elo.py            表を作って data/rating_elo.pkl に保存し、軽い確認を出す
        python scripts/rating_elo.py --check    さらに 2025-11-30 で切って作り直し、それ以前の値が完全に一致するか確かめる
"""
import sys, sqlite3
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
COLS = ["rating", "rating_rank", "rating_vs_mean", "rating_vs_max", "rating_trend3", "rating_n"]


def kfac(n):
    return 32.0 if n < 10 else (24.0 if n < 50 else 16.0)


def build(run: pd.DataFrame) -> pd.DataFrame:
    run = run[run["status"] == "出走"].sort_values(["date", "race_id"]).reset_index(drop=True)
    r, n, hist = {}, {}, {}          # 馬 → 今の値 / 完走した回数 / 過去の発走前の値の並び
    out = []
    for date, day in run.groupby("date", sort=True):
        upd = []
        for rid, g in day.groupby("race_id", sort=False):
            h = g["horse_id"].tolist()
            pre = np.array([r.get(x, 1500.0) for x in h])
            tr = np.array([pre[i] - hist[x][-3] if len(hist.get(x, ())) >= 3 else np.nan for i, x in enumerate(h)])
            out.append(pd.DataFrame({"race_id": rid, "horse_id": h, "rating": pre,
                                     "rating_rank": pd.Series(pre).rank(pct=True).values, "rating_vs_mean": pre - pre.mean(),
                                     "rating_vs_max": pre - pre.max(), "rating_trend3": tr, "rating_n": [n.get(x, 0) for x in h]}))
            ok = ((g["res_status"] == "完走") & g["res_finish"].notna()).values
            if ok.sum() < 2:
                continue
            hh = [x for x, o in zip(h, ok) if o]; rr = pre[ok]; fin = g["res_finish"].values[ok].astype(float); m = len(hh)
            P = 1 / (1 + 10 ** (-(rr[:, None] - rr[None, :]) / 400)); np.fill_diagonal(P, 0)
            S = (fin[:, None] < fin[None, :]) + 0.5 * (fin[:, None] == fin[None, :]); np.fill_diagonal(S, 0)
            E, A = P.sum(1) / (m - 1), S.sum(1) / (m - 1)
            for x, e, a, p0 in zip(hh, E, A, rr):
                upd.append((x, float(np.clip(kfac(n.get(x, 0)) * (a - e), -40, 40)), p0))
        for x, dlt, p0 in upd:          # その日が終わってからまとめて更新
            r[x] = r.get(x, 1500.0) + dlt; n[x] = n.get(x, 0) + 1; hist.setdefault(x, []).append(p0)
    return pd.concat(out, ignore_index=True)


def main():
    con = sqlite3.connect(ROOT / "data" / "keiba.db")
    run = pd.read_sql("select race_id, horse_id, date, status, res_status, res_finish from run", con)
    t = build(run)
    t.to_pickle(ROOT / "data" / "rating_elo.pkl")
    print(f"{len(t)}行 / {t.race_id.nunique()}レース / {t.horse_id.nunique()}頭 → data/rating_elo.pkl（{run.date.min()}〜{run.date.max()}）")
    x = t.merge(run[["race_id", "horse_id", "date", "res_finish"]], on=["race_id", "horse_id"]); x = x[x.date >= "2019-01-01"]
    print("(a) 分布（2019年〜の発走前の値）:", x["rating"].describe(percentiles=[.01, .1, .5, .9, .99]).round(1).to_dict())
    print("    完走0回（1500のまま）の行の割合:", round((x.rating_n == 0).mean() * 100, 1), "%")
    x["win"] = (x.res_finish == 1).astype(int); nr = x.race_id.nunique()
    top = x.loc[x.groupby("race_id")["rating"].idxmax()]
    print(f"(b) 2019年〜 {nr}レース: 全体の勝率 {x.win.mean()*100:.1f}%、レーティング1位の馬の勝率 {top.win.mean()*100:.1f}%")
    x["順位"] = x.groupby("race_id")["rating"].rank(ascending=False, method="first")
    print("    レーティングの順位ごとの勝率%:", (x[x["順位"] <= 6].groupby("順位")["win"].mean() * 100).round(1).to_dict())
    x["帯"] = pd.cut(x["rating_vs_mean"], [-999, -100, -50, -20, 20, 50, 100, 999])
    print("    出走馬の平均との差ごとの勝率%:", (x.groupby("帯", observed=True)["win"].mean() * 100).round(1).to_dict())
    if "--check" in sys.argv:
        cut = "2025-11-30"; t2 = build(run[run.date <= cut])
        a = t.merge(run[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"]); a = a[a.date <= cut].sort_values(["race_id", "horse_id"]).reset_index(drop=True)
        b = t2.sort_values(["race_id", "horse_id"]).reset_index(drop=True)
        same = len(a) == len(b) and all(np.allclose(a[c].values, b[c].values, rtol=0, atol=0, equal_nan=True) for c in COLS)
        print(f"(c) {cut} で切って作り直し: {len(b)}行、それ以前の値は {'完全に一致' if same else '一致しない（未来が混ざっている）'}")
        # 同じ日の結果を使っていないことの確かめ: 最後の日を1日ぶん消しても、その前の日までの値は変わらない（上と同じ理屈）。
        last = run.date.max(); t3 = build(run[run.date < last])
        a3 = t.merge(run[["race_id", "horse_id", "date"]], on=["race_id", "horse_id"]); a3 = a3[a3.date < last].sort_values(["race_id", "horse_id"]).reset_index(drop=True)
        b3 = t3.sort_values(["race_id", "horse_id"]).reset_index(drop=True)
        print("    最後の1日を消して作り直し:", "完全に一致" if all(np.array_equal(a3[c].values, b3[c].values, equal_nan=True) for c in COLS) else "一致しない")


if __name__ == "__main__":
    main()
