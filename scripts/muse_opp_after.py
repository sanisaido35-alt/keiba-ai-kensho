"""Museの提案P1（相談/008）: 前走の相手が、その後（今日より前）どれだけ勝ったか（2026-12-08）。
  今日のレースの日を D、その馬の前走を R（日付 dR）とする。
  x_opp_after = R で一緒に走った相手 k それぞれの「dR より後・D より前」のレースでの勝率、の平均。
  その期間に1走もしていない相手は平均から除く。該当する相手が1頭もいなければ空欄。
  使うのは D より前の日の結果だけ（同じ日のレースも使わない）。オッズ・人気は使わない。
出力: data/兵庫全/dataset_x.pkl に x_opp_after 列を足す、reports/兵庫全/feats_opp.json
検査: --check のとき、3つの日について「その日以降の結果を全部消したデータ」で作り直して一致するか確かめる。
"""
import json, os, sqlite3, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全")
sys.path.insert(0, "scripts"); import region
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def compute(run):
    """run: race_id, horse_id, date, res_finish（走った行だけ）。戻り値: (race_id, horse_id) ごとの x_opp_after。"""
    r = run.dropna(subset=["res_finish"]).copy()
    r["dn"] = (pd.to_datetime(r["date"]) - pd.Timestamp("1990-01-01")).dt.days
    r["win"] = (r["res_finish"] == 1).astype(int)
    r = r.sort_values(["horse_id", "dn", "race_id"]).reset_index(drop=True)
    r["prev_race"] = r.groupby("horse_id")["race_id"].shift(1)
    r["prev_dn"] = r.groupby("horse_id")["dn"].shift(1)
    # 馬ごとの日付と勝ちの累計（日付の小さい順）
    grp = {h: (g["dn"].to_numpy(), np.r_[0, g["win"].cumsum().to_numpy()]) for h, g in r.groupby("horse_id")}
    t = r.dropna(subset=["prev_race"])[["race_id", "horse_id", "dn", "prev_race", "prev_dn"]]
    mem = r[["race_id", "horse_id"]].rename(columns={"race_id": "prev_race", "horse_id": "k"})
    pr = t.merge(mem, on="prev_race")
    pr = pr[pr["k"] != pr["horse_id"]]
    n = np.zeros(len(pr)); w = np.zeros(len(pr))
    pr = pr.sort_values("k").reset_index(drop=True)
    for k, idx in pr.groupby("k").indices.items():
        dts, cw = grp[k]
        lo = np.searchsorted(dts, pr["prev_dn"].to_numpy()[idx], side="right")   # dR より後
        hi = np.searchsorted(dts, pr["dn"].to_numpy()[idx], side="left")         # D より前
        n[idx] = hi - lo; w[idx] = cw[hi] - cw[lo]
    pr["rate"] = np.where(n > 0, w / np.maximum(n, 1), np.nan)
    return pr.groupby(["race_id", "horse_id"])["rate"].mean().rename("x_opp_after").reset_index()


def main():
    con = sqlite3.connect(r"C:/Users/TAKUJI/Documents/keiba_ai/data/keiba_all.db")
    run = pd.read_sql("select race_id, horse_id, date, res_finish from run", con)
    run["race_id"] = run["race_id"].astype(str)
    x = compute(run)
    if "--check" in sys.argv:
        for D in ["2009-06-17", "2016-03-02", "2024-10-10"]:
            cut = run.copy(); cut = cut[cut["date"] <= D]; cut.loc[cut["date"] == D, "res_finish"] = 0.5   # 当日の結果は消す（走ったことだけ残す）
            ids = run.loc[run["date"] == D, "race_id"].unique()
            a = x[x["race_id"].isin(ids)].set_index(["race_id", "horse_id"])["x_opp_after"]
            b = compute(cut); b = b[b["race_id"].isin(ids)].set_index(["race_id", "horse_id"])["x_opp_after"]
            j = pd.concat([a, b], axis=1, keys=["a", "b"])
            print(D, "行", len(j), "ずれの最大", float((j["a"] - j["b"]).abs().max()), "片方だけ空欄", int((j["a"].isna() != j["b"].isna()).sum()))
    d = pd.read_pickle(region.DATA / "dataset_x.pkl").drop(columns=["x_opp_after"], errors="ignore")
    d["race_id"] = d["race_id"].astype(str)
    d = d.merge(x, on=["race_id", "horse_id"], how="left")
    d.to_pickle(region.DATA / "dataset_x.pkl")
    base = json.load(open(os.path.join(ROOT, "reports", "兵庫", "m026_features.json"), encoding="utf-8"))
    json.dump(base + ["x_opp_after"], open(os.path.join(ROOT, "reports", "兵庫全", "feats_opp.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("値がある割合", round(float(d["x_opp_after"].notna().mean()), 3)); print(d["x_opp_after"].describe().round(4).to_string())


if __name__ == "__main__":
    main()
