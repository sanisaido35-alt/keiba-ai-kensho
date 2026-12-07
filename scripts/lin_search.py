"""lin03 の配分（倍率）を、場ごとに探す（2026-11-29 ユーザー依頼「何万通りも試して、回収率が一番高いのはどれか」
「場ごとに細かく押し引きして比べたい」）。

  点数 = Σ（形で決まる点 × 倍率）。形（lin03_contrib.pkl）は固定で、倍率だけ変える。場ごとにレースは別なので、場ごとに別々に探す。
  1通りの採点:
    1. 点数 → 勝率（レース内で割り振る）。強さ（全体に掛ける数）は、その月より前の月の予想で一番当てはまった値を使う（過去だけ）
    2. ルール③: 10〜20倍 かつ 期待値1.2以上 の馬に絞り、その中で期待値最大の1頭（1レース1点）。2019-03〜2026-10、確定オッズ
    3. 目的 = その場のルール③の回収率。点数が土台の半分未満になる倍率は選ばない
  探し方（ランダムなし・毎回同じ結果）:
    段階1: 配分の大きい特徴量から順に、倍率を 0 / 0.25 / 0.5 / 0.75 / 1 / 1.25 / 1.5 / 2 / 3 に変えて一番良いものに替える。全特徴量を1周し、
           良くならなくなるまで何周もする
    段階2: 今の倍率 × 0.8 / 0.9 / 1.1 / 1.25 で同じことをする（細かい押し引き）
  記録: reports/兵庫/lin_search_log.csv（試した全部）、reports/兵庫/lin03_配分_<場>.csv（一番良かった倍率）
使い方: python scripts/lin_search.py [--name lin03]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("KEIBA_REGION", "兵庫")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import region  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports" / os.environ["KEIBA_REGION"]
TRACKS = {"50": "園田", "51": "姫路"}
TAG = "lin03"
TEMPS = np.round(np.arange(0.5, 2.01, 0.05), 2)
STEP1 = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3]
STEP2 = [0.8, 0.9, 1.1, 1.25]


class Track:
    def __init__(self, meta, C):
        self.meta, self.C = meta.reset_index(drop=True), C
        rid = meta["race_id"].to_numpy()
        self.start = np.r_[0, np.flatnonzero(rid[1:] != rid[:-1]) + 1]
        self.gid = np.repeat(np.arange(len(self.start)), np.diff(np.r_[self.start, len(rid)]))
        self.odds = meta["res_win_odds"].to_numpy(dtype=float)
        self.y = meta["y_win"].to_numpy(dtype=float)
        ro = 1 / self.odds
        self.q = ro / np.add.reduceat(ro, self.start)[self.gid]
        mon = meta["date"].astype(str).str[:7].to_numpy()
        self.months, mi = np.unique(mon, return_inverse=True)
        self.race_month = mi[self.start]
        self.evalrow = (meta["date"] >= os.environ.get("LIN_EVAL_START", "2019-03-01")).to_numpy() & (meta["date"] < "2026-11-01").to_numpy()
        self.band = (self.odds >= 10) & (self.odds < 20) & self.evalrow
        self.win_row = self.y == 1

    def probs(self, s):
        # 強さを過去の月だけで選ぶ
        ll = np.zeros((len(TEMPS), len(self.months)))
        ps = []
        for k, t in enumerate(TEMPS):
            z = t * s
            mx = np.maximum.reduceat(z, self.start)
            e = np.exp(z - mx[self.gid])
            p = e / np.add.reduceat(e, self.start)[self.gid]
            ps.append(p)
            lw = np.log(np.clip(np.add.reduceat(np.where(self.win_row, p, 0), self.start), 1e-12, 1))
            ll[k] = np.bincount(self.race_month, weights=lw, minlength=len(self.months))
        cum = np.cumsum(ll, axis=1) - ll   # その月より前の合計
        best = np.where(np.arange(len(self.months)) == 0, int(np.argmin(np.abs(TEMPS - 1))), cum.argmax(axis=0))
        rowk = best[self.race_month][self.gid]
        P = np.vstack(ps)
        return P[rowk, np.arange(len(s))]

    def score(self, mult):
        p = self.probs(self.C @ mult)
        ev = p * self.odds
        cand = self.band & (ev >= 1.2)
        mx = np.maximum.reduceat(np.where(cand, ev, -1.0), self.start)
        pick = cand & (ev == mx[self.gid])
        n = int(pick.sum())
        if n == 0:
            return {"点数": 0, "回収率": 0.0, "的中": 0, "的中倍率": 0.0}, p, pick
        h = self.y[pick].sum()
        return {"点数": n, "回収率": round(float((self.y * self.odds)[pick].sum() / n * 100), 2), "的中": int(h),
                "的中倍率": round(float(h / self.q[pick].sum()), 4)}, p, pick


def search(tr, feats, order, name, log_rows, t0, init=None):
    mult = np.ones(len(feats)) if init is None else init.copy()
    base, _, _ = tr.score(mult)
    min_n = base["点数"] * 0.5
    cur = base
    n_eval = 1
    print(f"[{name}] 土台（倍率すべて1）: {base}", flush=True)
    for stage, steps in (("段階1", STEP1), ("段階2", STEP2)):
        for rnd in range(1, 31):
            changed = 0
            for j in order:
                best_v, best_r = mult[j], cur
                old = mult[j]
                cands = steps if stage == "段階1" else [old * s for s in steps]
                for v in cands:
                    if v == old:
                        continue
                    mult[j] = v
                    r, _, _ = tr.score(mult)
                    n_eval += 1
                    log_rows.append({"場": name, "段階": stage, "周": rnd, "特徴量": feats[j], "倍率": round(v, 4), **r})
                    if r["点数"] >= min_n and r["回収率"] > best_r["回収率"]:
                        best_v, best_r = v, r
                mult[j] = best_v
                if best_v != old:
                    changed += 1
                    cur = best_r
            print(f"[{name}] {stage} {rnd}周目: 替えた特徴量 {changed}個 → {cur}（試した数 {n_eval}、{time.time() - t0:.0f}秒）", flush=True)
            pd.DataFrame(log_rows).to_csv(REP / f"lin_search_log_{TAG}.csv", index=False, encoding="utf-8-sig")
            if changed == 0:
                break
    return mult, base, cur, n_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="lin03")
    ap.add_argument("--init-z", type=float, default=0, help="出発点の倍率 = 1 + a×tanh(市場Z/5)（配分表.csv の市場Z。0=すべて1から）")
    a = ap.parse_args()
    z = pd.read_pickle(region.DATA / f"{a.name}_contrib.pkl")
    meta, C, feats = z["meta"], z["C"].astype(float), z["feats"]
    ok = meta["res_win_odds"].notna() & (meta["res_win_odds"] > 0)
    meta, C = meta[ok].reset_index(drop=True), C[ok.to_numpy()]
    w = pd.read_csv(REP / f"{a.name}_weights.csv", encoding="utf-8-sig").set_index("特徴量")
    order = [feats.index(f) for f in w.sort_values("配分%", ascending=False).index]
    t0 = time.time()
    log_rows, summary, preds = [], [], []
    global TAG
    tag = a.name + (f"_z{a.init_z:g}" if a.init_z else "")
    init = None
    if a.init_z:
        zt = pd.read_csv(ROOT / "配分表.csv", encoding="utf-8-sig").set_index("特徴量")
        mz = ((zt["市場Z_前半"] + zt["市場Z_後半"]) / np.sqrt(2)).reindex(feats).fillna(0).to_numpy()
        init = 1 + a.init_z * np.tanh(mz / 5)
    TAG = tag
    for code, name in TRACKS.items():
        m = meta["race_id"].astype(str).str[4:6] == code
        tr = Track(meta[m], C[m.to_numpy()])
        mult, base, best, n_eval = search(tr, feats, order, name, log_rows, t0, init)
        r, p, pick = tr.score(mult)
        # 年ごとの成績（運で選んでいないかを見る）
        yr = tr.meta["date"].astype(str).str[:4].to_numpy()
        years = {}
        _, p1, pick1 = tr.score(np.ones(len(feats)))
        for y in sorted(set(yr[tr.evalrow])):
            k, k1 = pick & (yr == y), pick1 & (yr == y)
            years[y] = (round(float((tr.y * tr.odds)[k].sum() / max(k.sum(), 1) * 100), 1),
                        round(float((tr.y * tr.odds)[k1].sum() / max(k1.sum(), 1) * 100), 1))
        summary.append({"場": name, "試した数": n_eval, "土台": base, "一番良い": best, "年ごと(探した倍率, 土台)": years})
        out = pd.DataFrame({"特徴量": feats, "説明": w.reindex(feats)["説明"].to_numpy(), "配分%（倍率1のとき）": w.reindex(feats)["配分%"].to_numpy(),
                            "倍率": np.round(mult, 4)}).sort_values("配分%（倍率1のとき）", ascending=False)
        out.to_csv(REP / f"{tag}_配分_{name}.csv", index=False, encoding="utf-8-sig")
        o = tr.meta.copy()
        o["p"] = p
        preds.append(o)
    p = pd.concat(preds, ignore_index=True)
    p["p_mkt"] = (1 / p["res_win_odds"]) / (1 / p["res_win_odds"]).groupby(p["race_id"]).transform("sum")
    p["p_raw"] = p["p_blend"] = p["p"]
    PREDS = ROOT / "experiments" / os.environ["KEIBA_REGION"] / "preds"
    p[p["date"] < config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{tag}best.pkl")
    p[p["date"] >= config.HOLDOUT_START].reset_index(drop=True).to_pickle(PREDS / f"{tag}best_final.pkl")
    for s in summary:
        print(s, flush=True)
    pd.to_pickle(summary, REP / f"{tag}_search_summary.pkl")
    print(f"完了 {time.time() - t0:.0f}秒", flush=True)


if __name__ == "__main__":
    main()
