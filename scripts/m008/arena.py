"""闘技場: 複数のモデルを同じ条件で戦わせて、優秀なものだけを残す。

モデル = experiments/models/<名前>.json の設定1つ。
    {
      "groups": ["base", "figure", ...],   使う特徴量グループ（features.FEATURE_GROUPS）
      "objective": "win" | "top3" | "rank",  何を学習するか（rank は着順の順位学習）
      "params": {...},                      LightGBM の設定の上書き
      "rounds": 400,
      "parent": "m002", "note": "なぜこのモデルを作ったか"
    }

全モデル共通の条件:
    - 検証期間（config.VALID_START〜HOLDOUT_START）を1か月ずつ、その月より前のデータだけで学習して予測
    - 勝率はレース内で合計1にして、さらに「その月より前の月の予測」だけで温度補正する（確率の正しさを合わせる）
    - 封印期間は使わない（final コマンドで、王者だけを1回確認する）

成績の基準:
    期待値は必ず「モデル単体の勝率 × オッズ」で出す（市場と混ぜた勝率は使わない）。
    合格条件  見積もった期待値どおりに実際に戻ってくること
              - 期待値の帯（1.0〜1.2、1.2〜1.5、1.5〜2.0、2.0以上）ごとに、実際の回収率がその帯の下限以上
              - 期待値1.0以上の全体で、回収率の95%区間の下限が100%以上
    主指標    選んだ上積み = 期待値1.0以上で選んだ馬の回収率 − 同じオッズの馬を全部買ったときの回収率
    補助      同じオッズ帯の中でのズレ（同じ10倍台でも、モデル8%の馬が8%、15%の馬が15%勝っているか）
              単体の当てはまり、市場にない情報の量（市場と合成したときの改善。参考）
    回収率は確定オッズでの参考値。

王者の交代:
    合格条件を満たした挑戦者が、王者に「偶然ではなく」勝っているときだけ交代できる。
    レースごとの当てはまりの差を使い、検証期間での試行回数が増えるほど厳しい基準にする。

使い方:
    .venv\\Scripts\\python.exe scripts\\arena.py run m001 m002 ...   モデルを戦わせる（結果は台帳と成績表に残る）
    .venv\\Scripts\\python.exe scripts\\arena.py board              成績表を表示
    .venv\\Scripts\\python.exe scripts\\arena.py duel m002          王者と比べる（勝っていれば交代の候補）
    .venv\\Scripts\\python.exe scripts\\arena.py promote m002       王者を交代する（あなたの承認のあとで実行）
    .venv\\Scripts\\python.exe scripts\\arena.py final              王者を封印期間で最終確認する（1回だけ）
    .venv\\Scripts\\python.exe scripts\\arena.py report             全モデルの回収率・オッズ帯別成績をHTMLレポートに出す
"""
import json
import sys
from datetime import datetime
from pathlib import Path
from statistics import NormalDist

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from features import feature_columns  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
import region  # noqa: E402  他場版: 地区ごとに experiments/<地区>/ と data/<地区>/ を使う
EXP = region.EXP
MODELS = EXP / "models"
PREDS = EXP / "preds"
LEDGER = EXP / "ledger.jsonl"
CHAMPION = EXP / "champion.json"

BASE_PARAMS = {
    "learning_rate": 0.03, "num_leaves": 31, "min_data_in_leaf": 100, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": 0,
}
MIN_PAST_RACES = 300          # 補正・合成の重みを決めるのに必要な過去の予測数
EV_THRESHOLDS = [1.0, 1.2, 1.5]
EV_BINS = [1.0, 1.2, 1.5, 2.0, 1e9]
EV_LABELS = ["1.0〜1.2", "1.2〜1.5", "1.5〜2.0", "2.0以上"]
MIN_BIN_BETS = 200
FINE_ODDS = [1, 1.5, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, 1e9]
GRID = np.round(np.arange(0, 1.01, 0.05), 2)
TEMPS = np.round(np.arange(0.5, 2.51, 0.05), 2)


# ---------------- 共通の計算 ----------------
def norm(p, rid):
    p = pd.Series(np.asarray(p, dtype=float), index=rid.index)
    return p / p.groupby(rid).transform("sum")


def per_race_ll(p, win, rid) -> pd.Series:
    x = pd.DataFrame({"p": np.clip(np.asarray(p, dtype=float), 1e-6, 1), "w": np.asarray(win), "r": np.asarray(rid)})
    x = x[x["w"] == 1]
    return -np.log(x["p"]).groupby(x["r"]).mean()


def power_norm(p, rid, t):
    return norm(np.exp(t * np.log(np.clip(np.asarray(p, dtype=float), 1e-6, 1))), rid)


def blend(pm, pk, rid, w):
    z = np.exp(w * np.log(np.clip(pm, 1e-6, 1)) + (1 - w) * np.log(np.clip(pk, 1e-6, 1)))
    return norm(z, rid)


SEG_P = [0, .03, .06, .1, .15, .2, .3, .5, 1.01]
SEG_FIELD = [0, 8, 10, 99]
SEG_K = 20      # 実際の勝ち数が少ない区分は補正を1倍に近づける（勝ち数の単位）


def _seg_key(x):
    field = x.groupby("race_id")["race_id"].transform("size")
    return (pd.cut(x["p_in"], SEG_P, labels=False).astype(str) + "_" +
            pd.cut(field, SEG_FIELD, labels=False).astype(str))


def _seg_ratio(past):
    s = past.assign(k=_seg_key(past)).groupby("k").agg(w=("y_win", "sum"), e=("p_in", "sum"))
    return (s["w"] + SEG_K) / (s["e"] + SEG_K)


def segment_calibrate(p, past=None):
    """AIの勝率の高さ × 頭数 の区分ごとに、過去の実際の勝率に合わせて勝率を直す（オッズは使わない）。
    past を渡さないときは、各月について「その月より前の月」だけで補正の倍率を決める。"""
    x = p.assign(p_in=p["p"])
    out = pd.Series(np.nan, index=p.index)
    months = [None] if past is not None else sorted(x["month"].unique())
    for m in months:
        hist = past.assign(p_in=past["p_temp"]) if past is not None else x[x["month"] < m]
        cur = x if m is None else x[x["month"] == m]
        if past is None and hist["race_id"].nunique() < MIN_PAST_RACES:
            out[cur.index] = cur["p_in"]
            continue
        r = _seg_key(cur).map(_seg_ratio(hist)).fillna(1.0)
        out[cur.index] = norm(cur["p_in"] * r, cur["race_id"]).values
    return out


def walk_choose(p: pd.DataFrame, fn, grid, col_out):
    """各月について、それより前の月のデータだけで最良のパラメータを選び、その月に適用する。"""
    p[col_out] = np.nan
    chosen = {}
    for m in sorted(p["month"].unique()):
        past = p[p["month"] < m]
        if past["race_id"].nunique() < MIN_PAST_RACES:
            continue
        best = min(grid, key=lambda g: per_race_ll(fn(past, g), past["y_win"], past["race_id"]).mean())
        chosen[m] = float(best)
        cur = p["month"] == m
        p.loc[cur, col_out] = fn(p[cur], best).values
    return chosen


# ---------------- 学習と予測 ----------------
def load_data() -> pd.DataFrame:
    d = pd.read_pickle(region.DATA / "dataset.pkl")
    d = d[d["date"] >= config.TRAIN_START].copy()
    d["y_win"] = (d["res_finish"] == 1).astype(int)
    d["y_top3"] = (d["res_finish"] <= 3).astype(int)
    d["y_rel"] = np.select([d["res_finish"] == 1, d["res_finish"] == 2, d["res_finish"] == 3], [3, 2, 1], 0)
    return d


def model_features(d, groups):
    cols = feature_columns(d, groups)
    assert cols, "特徴量が0個"
    assert not any(c.startswith(("y_", "res_", "p_", "raw_")) or "odds" in c or "ninki" in c for c in cols), \
        "ラベル・オッズ・人気が特徴量に入っている"
    return cols


LAST_ENS = {}   # 合議制の点数の平均とばらつき（割り引きの強さを後から比べるために保存）


def fit_predict(cfg, train, test, feats):
    ens = cfg.get("ensemble")
    if ens:
        # 合議制: 種と使うデータを変えたモデルを何体か作り、点数の平均から「意見のばらつき」を割り引く
        # （自信のない馬を期待値で拾わないため）。rank は点数、win/top3 は対数オッズで平均する
        one = {k: v for k, v in cfg.items() if k != "ensemble"}
        scores, model = [], None
        for i in range(ens.get("n", 5)):
            c = {**one, "params": {**one.get("params", {}), "seed": i, "bagging_seed": i,
                                   "feature_fraction_seed": i, "bagging_fraction": 0.7, "feature_fraction": 0.7}}
            raw, model = fit_predict(c, train, test, feats)
            raw = np.clip(raw, 1e-9, None)
            scores.append(np.log(raw) if one.get("objective") == "rank" else np.log(raw / np.clip(1 - raw, 1e-9, None)))
        s = np.vstack(scores)
        LAST_ENS["mean"], LAST_ENS["std"] = s.mean(axis=0), s.std(axis=0)
        z = s.mean(axis=0) - ens.get("k", 1.0) * s.std(axis=0)
        return (np.exp(z) if one.get("objective") == "rank" else 1 / (1 + np.exp(-z))), model
    params = {**BASE_PARAMS, **cfg.get("params", {})}
    if cfg.get("contri"):
        # 配分: 特徴量ごとに「分かれ目に選ばれやすさ」を何倍にするか（1=そのまま、0.5=薄く、2=濃く）
        # キーは特徴量名、または末尾が _ の接頭辞。後に書いたものが優先
        fac = []
        for c in feats:
            v = 1.0
            for pat, x in cfg["contri"].items():
                if c == pat or (pat.endswith("_") and c.startswith(pat)):
                    v = x
            fac.append(v)
        params["feature_contri"] = fac
    obj = cfg.get("objective", "win")
    rounds = cfg.get("rounds", 400)

    def recency_w(tr):
        # 配分: 新しいレースほど重く学習する（半減期 recency_hl 年、予想する月の初日から見た古さ）。
        # 同じレースの馬は同じ日付なので、順位学習でもレースの中では同じ重みになる
        if not cfg.get("recency_hl"):
            return None
        age = (pd.to_datetime(test["date"]).min() - pd.to_datetime(tr["date"])).dt.days / 365
        return 0.5 ** (age.to_numpy() / cfg["recency_hl"])

    if obj == "rank":
        tr = train.sort_values(["race_id", "umaban"])
        params.update({"objective": "lambdarank", "metric": "ndcg"})
        # 2026-12-11（相談/078）: 以前は順位学習に recency_hl の重みが渡っていなかった（m012 は recency_hl なしなので結果は変わらない）
        ds = lgb.Dataset(tr[feats], tr["y_rel"], group=tr.groupby("race_id", sort=False).size().values, weight=recency_w(tr))
        model = lgb.train(params, ds, rounds)
        return np.exp(model.predict(test[feats])), model
    params["objective"] = "binary"
    ds = lgb.Dataset(train[feats], train["y_win" if obj == "win" else "y_top3"], weight=recency_w(train))
    model = lgb.train(params, ds, rounds)
    return model.predict(test[feats]), model


def run_model(name: str, d: pd.DataFrame, final=False) -> pd.DataFrame:
    cfg = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
    feats = [c for c in model_features(d, cfg["groups"]) if c not in set(cfg.get("drop", []))]   # drop: 外す列
    if cfg.get("keep"):   # keep: この列だけ使う（配分表から作ったモデル）
        feats = [c for c in feats if c in set(cfg["keep"])]
    start = config.HOLDOUT_START if final else config.VALID_START
    end = "9999" if final else config.HOLDOUT_START
    months = pd.period_range(start[:7], (d["date"].max() if final else end)[:7], freq="M")
    outs, imp = [], pd.Series(0.0, index=feats)
    for m in months:
        lo = max(str(m.start_time.date()), start)
        hi = min(str((m + 1).start_time.date()), end)
        test = d[(d["date"] >= lo) & (d["date"] < hi)]
        if test.empty:
            continue
        train = d[d["date"] < lo]
        if not final:
            train = train[train["date"] < config.HOLDOUT_START]
        raw, model = fit_predict(cfg, train, test, feats)
        o = test[["race_id", "horse_id", "date", "res_finish", "res_ninki", "res_win_odds", "y_win"]].copy()
        o["raw"] = raw
        if cfg.get("ensemble"):
            o["ens_mean"], o["ens_std"] = LAST_ENS["mean"], LAST_ENS["std"]
        outs.append(o)
        imp += pd.Series(model.feature_importance("gain"), index=feats)
    p = pd.concat(outs, ignore_index=True)
    p = p.dropna(subset=["res_win_odds"]).reset_index(drop=True)
    p["month"] = p["date"].str[:7]
    p["p_raw"] = norm(p["raw"], p["race_id"])
    p["p_mkt"] = norm(1 / p["res_win_odds"], p["race_id"])
    if final:
        # 封印期間では、検証期間の予測から決めた補正・合成の重みをそのまま使う
        val = pd.read_pickle(PREDS / f"{name}.pkl")
        t = val.attrs["temps"][max(val.attrs["temps"])]
        w = val.attrs["blend_w"][max(val.attrs["blend_w"])]
        p["p"] = power_norm(p["p_raw"], p["race_id"], t)
        if cfg.get("calib") == "segment":
            p["p"] = segment_calibrate(p, past=val)
        p["p_blend"] = blend(p["p"], p["p_mkt"], p["race_id"], w)
        p.attrs.update({"temps": {"final": t}, "blend_w": {"final": w}})
    else:
        temps = walk_choose(p, lambda x, t: power_norm(x["p_raw"], x["race_id"], t), TEMPS, "p")
        p["p"] = p["p"].fillna(p["p_raw"])
        p["p_temp"] = p["p"]
        if cfg.get("calib") == "segment":
            p["p"] = segment_calibrate(p)
        bw = walk_choose(p, lambda x, w: blend(x["p"], x["p_mkt"], x["race_id"], w), GRID, "p_blend")
        p.attrs.update({"temps": temps, "blend_w": bw})
    p.attrs["importance"] = (imp / imp.sum()).sort_values(ascending=False).head(15).round(4).to_dict()
    p.attrs["n_features"] = len(feats)
    return p


# ---------------- 評価 ----------------
def bet_stats(b, rng):
    n = len(b)
    if n == 0:
        return {"bets": 0, "hits": 0, "roi": float("nan"), "roi_ex_top3": float("nan"), "ci95": [float("nan")] * 2}
    ret = (b["res_win_odds"] * (b["res_finish"] == 1)).to_numpy()
    boot = rng.choice(ret, (1000, n)).mean(axis=1)
    return {"bets": n, "hits": int((ret > 0).sum()), "roi": float(ret.mean()),
            "roi_ex_top3": float((ret.sum() - np.sort(ret)[-3:].sum()) / n),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def evaluate(p: pd.DataFrame) -> dict:
    e = p.dropna(subset=["p_blend"])
    ll = {k: float(per_race_ll(e[k], e["y_win"], e["race_id"]).mean()) for k in ["p", "p_raw", "p_mkt", "p_blend"]}
    bins = [0, .02, .05, .1, .2, .4, 1]
    cal = e.assign(b=pd.cut(e["p"], bins)).groupby("b", observed=True).agg(
        n=("y_win", "size"), pred=("p", "mean"), actual=("y_win", "mean"))
    ece = float((cal["n"] * (cal["pred"] - cal["actual"]).abs()).sum() / cal["n"].sum())
    rng = np.random.default_rng(0)
    e = e.assign(ev=e["p"] * e["res_win_odds"])
    evc = ev_calibration(e, rng)
    sel = selected_bets(e, rng)
    main = next(r for r in sel if r["main"])
    evc["passed"] = main["点数"] >= 300 and main["95%下限"] >= 1.0
    evc["reason"] = "" if evc["passed"] else (
        f"本命ルール（{main['ルール']}）で{main['点数']}点・回収率{main['実際の回収率']:.0%}・95%下限{main['95%下限']:.0%}")
    evc["worst_gap"] = main["実際の回収率"] - main["見積もった期待値"] if main["点数"] else float("nan")
    return {
        "selected": sel,
        "ev_cal": evc["bins"], "lift": evc["lift"], "worst_gap": evc["worst_gap"], "picks_roi": evc["picks_roi"], "base_roi": evc["base_roi"], "passed": evc["passed"], "fail_reason": evc["reason"],
        "same_odds_err": same_odds_error(e),
        "period": f"{e['date'].min()}〜{e['date'].max()}", "n_races": int(e["race_id"].nunique()),
        "ll": ll, "gain": ll["p_mkt"] - ll["p_blend"],
        "blend_w": float(np.mean(list(p.attrs["blend_w"].values()))) if p.attrs["blend_w"] else float("nan"),
        "ece": ece, "calibration": cal.round(4).reset_index().astype({"b": str}).to_dict("records"),
        "bets": {str(t): bet_stats(e[e["ev"] >= t], rng) for t in EV_THRESHOLDS},
    }


SEL_THRESHOLDS = [1.1, 1.2, 1.5]
SEL_CAPS = [20, 50]       # 実戦で使うのは20倍未満と50倍未満だけ（10倍未満は点数不足、上限なしは大穴の過大評価で全滅）
MAIN_RULE = (1.2, 50)     # 本命ルール: 1レース1頭・期待値1.2以上・50倍未満（後から都合のいいルールを選ばないよう、先に決めておく）


def selected_bets(e: pd.DataFrame, rng) -> list[dict]:
    """より抜いた単勝: 1レースにつき期待値が一番高い1頭だけ、期待値がしきい値以上なら買う。"""
    top = e.sort_values("ev", ascending=False).groupby("race_id").head(1)
    rows = []
    for cap in SEL_CAPS:
        for t in SEL_THRESHOLDS:
            b = top[(top["ev"] >= t) & ((top["res_win_odds"] < cap) if cap else True)]
            st = bet_stats(b, rng)
            mid = b["date"].quantile(0.5, interpolation="nearest") if len(b) else None
            ret = b["res_win_odds"] * b["y_win"]
            rows.append({"ルール": f"期待値{t}以上・{str(cap) + '倍未満' if cap else 'オッズ上限なし'}",
                         "main": (t, cap) == MAIN_RULE, "点数": st["bets"],
                         "見積もった期待値": float(b["ev"].mean()) if len(b) else float("nan"),
                         "実際の回収率": st["roi"], "95%下限": st["ci95"][0], "95%上限": st["ci95"][1],
                         "前半の回収率": float(ret[b["date"] <= mid].mean()) if len(b) else float("nan"),
                         "後半の回収率": float(ret[b["date"] > mid].mean()) if len(b) else float("nan")})
    return rows


def ev_calibration(e: pd.DataFrame, rng) -> dict:
    """見積もった期待値どおりに戻っているか。期待値はモデル単体の勝率 × オッズ。"""
    b = e[e["ev"] >= 1.0].copy()
    b["ret"] = b["res_win_odds"] * b["y_win"]
    b["bin"] = pd.cut(b["ev"], EV_BINS, labels=EV_LABELS, right=False)
    rows, reasons = [], []
    for lab, lo in zip(EV_LABELS, EV_BINS):
        s = b[b["bin"] == lab]
        st = bet_stats(s, rng)
        rows.append({"帯": lab, "点数": st["bets"], "見積もった期待値": float(s["ev"].mean()) if len(s) else float("nan"),
                     "実際の回収率": st["roi"], "95%下限": st["ci95"][0],
                     "見積もった勝率": float(s["p"].mean()) if len(s) else float("nan"),
                     "実際の勝率": float(s["y_win"].mean()) if len(s) else float("nan")})
        if st["bets"] >= MIN_BIN_BETS and st["roi"] < lo:
            reasons.append(f"期待値{lab}で回収率{st['roi']:.0%}（{lo:.0%}以上が必要）")
    allb = bet_stats(b, rng)
    if allb["bets"] == 0:
        reasons.append("期待値1.0以上の馬がいない")
    elif allb["ci95"][0] < 1.0:
        reasons.append(f"期待値1.0以上の回収率の95%下限が{allb['ci95'][0]:.0%}")
    # 選んだ上積み: 同じオッズの馬を「全部買った」ときの回収率と比べる（控除率と大穴の分はここで相殺される）
    fine = pd.cut(e["res_win_odds"], FINE_ODDS, right=False)
    band_roi = (e["res_win_odds"] * e["y_win"]).groupby(fine, observed=True).mean()
    base = float(pd.cut(b["res_win_odds"], FINE_ODDS, right=False).map(band_roi).astype(float).mean()) if len(b) else float("nan")
    ok = [r for r in rows if r["点数"] >= MIN_BIN_BETS]
    worst = min((r["実際の回収率"] - r["見積もった期待値"] for r in ok), default=float("nan"))
    return {"bins": rows, "worst_gap": worst, "picks_roi": allb["roi"], "base_roi": base, "lift": allb["roi"] - base,
            "passed": not reasons, "reason": "／".join(reasons)}


def _quantile_in_band(e: pd.DataFrame, k: int) -> pd.DataFrame:
    x = e.assign(band=pd.cut(e["res_win_odds"], ODDS_BANDS, labels=ODDS_LABELS, right=False))
    x["q"] = x.groupby("band", observed=True)["p"].transform(
        lambda s: pd.qcut(s.rank(method="first"), k, labels=False) if len(s) >= k else 0)
    return x


def same_odds_error(e: pd.DataFrame) -> float:
    """同じオッズ帯の中を、モデル勝率で5等分したときの「モデル勝率と実際の勝率の差」の加重平均。"""
    t = _quantile_in_band(e, 5).groupby(["band", "q"], observed=True).agg(
        n=("y_win", "size"), pred=("p", "mean"), act=("y_win", "mean"))
    return float((t["n"] * (t["pred"] - t["act"]).abs()).sum() / t["n"].sum())


def same_odds_table(e: pd.DataFrame) -> pd.DataFrame:
    x = _quantile_in_band(e, 3)
    x["q"] = x["q"].map({0: "モデル評価 低", 1: "モデル評価 中", 2: "モデル評価 高"})
    t = x.groupby(["band", "q"], observed=True).agg(頭数=("y_win", "size"), モデル勝率=("p", "mean"),
                                                   市場勝率=("p_mkt", "mean"), 実際の勝率=("y_win", "mean"))
    t.index = [f"{a} {b}" for a, b in t.index]
    return t


def n_trials() -> int:
    if not LEDGER.exists():
        return 0
    return sum(1 for line in LEDGER.open(encoding="utf-8")
               if line.strip() and not json.loads(line).get("final") and not json.loads(line).get("rescore"))


def required_z() -> float:
    """試行回数が増えるほど厳しくする（ボンフェローニ補正: 有意水準5%を試行回数で割る）。"""
    return NormalDist().inv_cdf(1 - 0.05 / max(n_trials(), 1))


def duel(challenger: str, champion: str) -> dict:
    a = pd.read_pickle(PREDS / f"{challenger}.pkl").dropna(subset=["p_blend"])
    b = pd.read_pickle(PREDS / f"{champion}.pkl").dropna(subset=["p_blend"])
    la = per_race_ll(a["p"], a["y_win"], a["race_id"])      # モデル単体の勝率で比べる
    lb = per_race_ll(b["p"], b["y_win"], b["race_id"])
    common = la.index.intersection(lb.index)
    diff = (lb[common] - la[common])                  # プラス=挑戦者のほうが良い
    z = float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))))
    return {"n_races": len(common), "mean_gain": float(diff.mean()), "z": z, "required_z": required_z(),
            "win": z > required_z()}


# ---------------- コマンド ----------------
def cmd_run(names):
    d = load_data()
    PREDS.mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"▶ {name} を戦わせています…", flush=True)
        p = run_model(name, d)
        p.to_pickle(PREDS / f"{name}.pkl")
        ev = evaluate(p)
        cfg = json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "name": name, "final": False,
               "config": cfg, "n_features": p.attrs["n_features"], **ev, "importance_top": p.attrs["importance"]}
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"   {'合格' if ev['passed'] else '不合格'}  選んだ上積み {ev['lift']*100:+.1f}pt（{ev['picks_roi']:.0%} vs 同じオッズを全部買う {ev['base_roi']:.0%}）"
              f"  同オッズ内のズレ {ev['same_odds_err']*100:.2f}pt  単体 {ev['ll']['p']:.4f}"
              f"  期待値1.2以上 回収率 {ev['bets']['1.2']['roi']:.1%}（{ev['bets']['1.2']['bets']}点）", flush=True)
        if not ev["passed"]:
            print(f"   理由: {ev['fail_reason']}", flush=True)
    print(f"\n検証期間での試行は通算 {n_trials()} 回")
    cmd_board()
    cmd_report()


def cmd_rescore(names):
    """学習し直さずに、保存済みの予測を今の基準で採点し直す（試行回数には数えない）。"""
    recs = {}
    for line in LEDGER.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if not r.get("final"):
                recs[r["name"]] = r
    for name in names or sorted(recs):
        if not (PREDS / f"{name}.pkl").exists() or name not in recs:
            continue
        p = pd.read_pickle(PREDS / f"{name}.pkl")
        ev = evaluate(p)
        old = recs[name]
        rec = {"time": datetime.now().isoformat(timespec="seconds"), "name": name, "final": False, "rescore": True,
               "config": old["config"], "n_features": old.get("n_features"), **ev,
               "importance_top": old.get("importance_top", {})}
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{name}: {'合格' if ev['passed'] else '不合格'} 上積み {ev['lift']*100:+.1f}pt（{ev['picks_roi']:.0%} vs {ev['base_roi']:.0%}）")
    cmd_board()
    cmd_report()


def latest_records():
    recs = {}
    for line in LEDGER.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if not r.get("final") and "selected" in r:
                recs[r["name"]] = r
    return recs


def cmd_board():
    recs = latest_records()
    champ = json.loads(CHAMPION.read_text(encoding="utf-8"))["name"] if CHAMPION.exists() else None
    rows = sorted(recs.values(), key=lambda r: (not r["passed"], -r.get("worst_gap", -9)))
    print(f"\n=== 成績表（検証期間 {rows[0]['period'] if rows else ''}）  ※王者=👑 ===")
    print("より抜いた単勝（1レース1頭・期待値1.2以上・50倍未満）で「見積もった期待値 → 実際の回収率」")
    print("合格 = 300点以上買って、回収率の95%区間の下限が100%以上")
    print(f"{'モデル':<8}{'判定':>6}{'点数':>7}{'見積':>7}{'実際':>7}{'95%区間':>14}{'前半':>7}{'後半':>7}  メモ")
    for r in rows:
        b1, b2 = r["bets"]["1.0"], r["bets"]["1.2"]
        mark = "👑" if r["name"] == champ else "  "
        m = next(x for x in r["selected"] if x["main"])
        print(f"{mark}{r['name']:<6}{'合格' if r['passed'] else '不合格':>6}{m['点数']:>7}{m['見積もった期待値']:>7.2f}"
              f"{m['実際の回収率']:>7.0%}{m['95%下限']:>7.0%}〜{m['95%上限']:<5.0%}{m['前半の回収率']:>7.0%}{m['後半の回収率']:>7.0%}"
              f"  {r['config'].get('note', '')[:30]}")
        continue
        print(f"{r['ll']['p']:>8.4f}"
              f"{b1['roi']:>10.1%}{b2['roi']:>10.1%}{b2['bets']:>7}  {r['config'].get('note', '')[:30]}")
    print(f"参考: 市場単体の当てはまり {rows[0]['ll']['p_mkt']:.4f}" if rows else "")


def cmd_duel(name):
    if not CHAMPION.exists():
        print("王者がまだいません。promote で最初の王者を決めてください。")
        return
    champ = json.loads(CHAMPION.read_text(encoding="utf-8"))["name"]
    r = duel(name, champ)
    print(f"{name} vs 王者 {champ}: {r['n_races']}レースで比較")
    print(f"  1レースあたりの当てはまりの差 {r['mean_gain']:+.5f}  z={r['z']:.2f}（必要 {r['required_z']:.2f}、試行{n_trials()}回）")
    print("  → 偶然ではなく王者より強い。交代の候補" if r["win"] else "  → 王者に勝ったとは言えない")


def cmd_promote(name):
    rec = latest_records().get(name)
    if not rec or not rec["passed"]:
        print(f"{name} は合格条件（見積もった期待値どおりに戻ること）を満たしていないので王者にできません")
        return
    if CHAMPION.exists():
        champ = json.loads(CHAMPION.read_text(encoding="utf-8"))["name"]
        r = duel(name, champ)
        if not r["win"]:
            print(f"{name} は王者 {champ} に有意に勝っていないので交代できません（z={r['z']:.2f} < {r['required_z']:.2f}）")
            return
    CHAMPION.write_text(json.dumps({"name": name, "since": datetime.now().isoformat(timespec="seconds")},
                                   ensure_ascii=False), encoding="utf-8")
    print(f"👑 王者を {name} にしました")


def cmd_final(name=None):
    champ = name or json.loads(CHAMPION.read_text(encoding="utf-8"))["name"]
    used = [json.loads(line) for line in LEDGER.open(encoding="utf-8") if line.strip() and json.loads(line).get("final")]
    if used:
        print(f"注意: 封印期間はすでに {len(used)} 回使われています（{[u['name'] for u in used]}）。")
        print("同じ期間を何度も使うと封印の意味がなくなります。続けるなら --force を付けてください。")
        if "--force" not in sys.argv:
            return
    d = load_data()
    p = run_model(champ, d, final=True)
    p.to_pickle(PREDS / f"{champ}_final.pkl")
    ev = evaluate(p)
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "name": champ, "final": True, **ev},
                           ensure_ascii=False) + "\n")
    print(f"【封印期間】{ev['period']} {ev['n_races']}レース  王者 {champ}")
    print(f"  市場との合成で {ev['gain']:+.4f}  単体 {ev['ll']['p']:.4f}  市場 {ev['ll']['p_mkt']:.4f}  確率のズレ {ev['ece']:.4f}")
    for t, b in ev["bets"].items():
        print(f"  期待値{t}以上: {b['bets']}点 回収率{b['roi']:.1%} 95%区間 {b['ci95'][0]:.0%}〜{b['ci95'][1]:.0%}")
    print("  より抜いた単勝（1レース1頭）:")
    for r in ev["selected"]:
        print(f"    {'★' if r['main'] else ' '}{r['ルール']}: {r['点数']}点 見積{r['見積もった期待値']:.2f} → 回収率{r['実際の回収率']:.0%}"
              f"（95%区間 {r['95%下限']:.0%}〜{r['95%上限']:.0%}）")


ODDS_BANDS = [0, 3, 5, 10, 20, 50, 1e9]
ODDS_LABELS = ["〜2.9倍", "3〜4.9倍", "5〜9.9倍", "10〜19.9倍", "20〜49.9倍", "50倍〜"]


def odds_band_tables(p: pd.DataFrame):
    e = p.dropna(subset=["p_blend"]).copy()
    e["band"] = pd.cut(e["res_win_odds"], ODDS_BANDS, labels=ODDS_LABELS, right=False)
    e["ret"] = e["res_win_odds"] * e["y_win"]
    e["ev"] = e["p"] * e["res_win_odds"]
    b = e[e["ev"] >= 1.0]
    bets = b.groupby("band", observed=False).agg(点数=("y_win", "size"), 的中=("y_win", "sum"),
                                               回収率=("ret", "mean"), モデル勝率=("p", "mean"))
    bets["的中率"] = bets["的中"] / bets["点数"]
    cal = e.groupby("band", observed=False).agg(頭数=("y_win", "size"), モデル勝率=("p", "mean"),
                                              市場勝率=("p_mkt", "mean"), 実際の勝率=("y_win", "mean"),
                                              全部買った回収率=("ret", "mean"))
    return bets[["点数", "的中", "的中率", "回収率", "モデル勝率"]], cal


def _html_table(df: pd.DataFrame, pct_cols=(), int_cols=()) -> str:
    h = "<table><tr><th></th>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr>"
    for idx, row in df.iterrows():
        h += f"<tr><th>{idx}</th>"
        for c, v in row.items():
            if pd.isna(v):
                s = "—"
            elif c in pct_cols:
                s = f"{v:.1%}"
            elif c in int_cols:
                s = f"{int(v):,}"
            else:
                s = f"{v:.4f}" if isinstance(v, float) else str(v)
            cls = ""
            if c in ("回収率", "実際の回収率", "95%下限") and not pd.isna(v):
                cls = ' class="good"' if v >= 1 else (' class="bad"' if v < 0.75 else "")
            h += f"<td{cls}>{s}</td>"
        h += "</tr>"
    return h + "</table>"


def cmd_report():
    recs = latest_records()
    rows = sorted(recs.values(), key=lambda r: (not r["passed"], -r.get("worst_gap", -9)))
    champ = json.loads(CHAMPION.read_text(encoding="utf-8"))["name"] if CHAMPION.exists() else None
    summ = pd.DataFrame([{
        "モデル": ("👑 " if r["name"] == champ else "") + r["name"],
        "メモ": r["config"].get("note", ""),
        "判定": "合格" if r["passed"] else "不合格",
        **{k: v for k, v in next(x for x in r["selected"] if x["main"]).items() if k not in ("main", "ルール")},
        "選んだ上積み(pt)": round(r["lift"] * 100, 1), "選んだ馬の回収率": r["picks_roi"], "同じオッズを全部買った回収率": r["base_roi"], "同オッズ内のズレ(pt)": round(r["same_odds_err"] * 100, 2),
        "当てはまり(単体)": r["ll"]["p"], "確率のズレ": r["ece"], "市場にない情報(参考)": r["gain"],
        **{f"EV{t}以上 点数": r["bets"][t]["bets"] for t in ["1.0", "1.2", "1.5"]},
        **{f"EV{t}以上 回収率": r["bets"][t]["roi"] for t in ["1.0", "1.2", "1.5"]},
        "EV1.2 95%区間": f"{r['bets']['1.2']['ci95'][0]:.0%}〜{r['bets']['1.2']['ci95'][1]:.0%}",
    } for r in rows]).set_index("モデル")
    pct = {c for c in summ.columns if "回収率" in c} 
    ints = {c for c in summ.columns if "点数" in c}
    mkt = rows[0]["ll"]["p_mkt"] if rows else float("nan")
    html = [f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>闘技場レポート</title>
<style>
:root{{--bg:#fff;--fg:#1a1a1a;--mut:#666;--line:#ddd;--head:#f4f4f4;--good:#0a7d32;--bad:#b3261e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151515;--fg:#eee;--mut:#aaa;--line:#333;--head:#222;--good:#5fd18a;--bad:#ff8a80}}}}
body{{background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif;margin:0;padding:16px;line-height:1.5}}
h1{{font-size:1.4em}} h2{{font-size:1.15em;margin-top:2em;border-bottom:1px solid var(--line)}} h3{{font-size:1em}}
.note{{color:var(--mut);font-size:.9em}} .wrap{{overflow-x:auto}}
table{{border-collapse:collapse;font-size:.85em;margin:.5em 0 1em}} th,td{{border:1px solid var(--line);padding:4px 8px;text-align:right;white-space:nowrap}}
th{{background:var(--head)}} td.good{{color:var(--good);font-weight:bold}} td.bad{{color:var(--bad)}}
</style></head><body>
<h1>闘技場レポート</h1>
<p class="note">作成 {datetime.now():%Y-%m-%d %H:%M} / 検証期間 {rows[0]['period'] if rows else ''}（{rows[0]['n_races'] if rows else 0}レース）/
検証期間での試行 通算{n_trials()}回 / 市場単体の当てはまり {mkt:.4f}</p>
<p class="note">⚠ 回収率はすべて<b>確定オッズ</b>での参考値。実際に買えるオッズでの成績は、記録係のデータが貯まってから測る。
期待値はすべて<b>モデル単体の勝率 × オッズ</b>。<b>合格</b>＝期待値の帯ごとに、実際の回収率がその帯の下限以上（期待値1.2〜1.5の馬なら120%以上）で、期待値1.0以上全体の95%下限が100%以上。
「選んだ上積み」＝期待値1.0以上で選んだ馬の回収率 − 同じオッズの馬を全部買ったときの回収率（控除率の分を差し引いた、選ぶ力そのもの）。「同オッズ内のズレ」＝同じオッズ帯の中で、モデルの勝率と実際の勝率の差（小さいほど8%の馬と15%の馬を見分けられている）。</p>
<h2>全モデルの成績</h2><div class="wrap">{_html_table(summ, pct, ints)}</div>"""]
    for r in rows:
        p = pd.read_pickle(PREDS / f"{r['name']}.pkl")
        bets, cal = odds_band_tables(p)
        evt = pd.DataFrame(r["ev_cal"]).set_index("帯")
        sot = same_odds_table(p.dropna(subset=["p_blend"]))
        imp = "、".join(f"{k}（{v:.0%}）" for k, v in list(r["importance_top"].items())[:8])
        html.append(f"""<h2>{'👑 ' if r['name'] == champ else ''}{r['name']}：{r['config'].get('note', '')}</h2>
<p class="note">目的: {r['config'].get('objective')} / 特徴量 {r['n_features']}個 / 判定 {'合格' if r['passed'] else '不合格：' + r['fail_reason']} / 選んだ上積み {r['lift']*100:+.1f}pt（{r['picks_roi']:.0%} vs 同じオッズを全部買う {r['base_roi']:.0%}）<br>重要度上位: {imp}</p>
<h3>より抜いた単勝（1レース1頭）のルール別成績 ※★が本命ルール。12ルールあるので、良く見えるものを後から選ぶと偶然を拾う</h3>
<div class="wrap">{_html_table(pd.DataFrame(r["selected"]).assign(ルール=lambda x: np.where(x["main"], "★", "") + x["ルール"]).drop(columns="main").set_index("ルール"), {"実際の回収率", "95%下限", "95%上限", "前半の回収率", "後半の回収率"}, {"点数"})}</div>
<h3>参考：期待値1.0以上を全部買った場合（期待値の帯別）</h3><div class="wrap">{_html_table(evt, {"実際の回収率", "95%下限", "見積もった勝率", "実際の勝率"}, {"点数"})}</div>
<h3>同じオッズ帯の中で見分けられているか（モデル評価で3等分）</h3><div class="wrap">{_html_table(sot, {"モデル勝率", "市場勝率", "実際の勝率"}, {"頭数"})}</div>
<h3>期待値1.0以上で買った馬（オッズ帯別）</h3><div class="wrap">{_html_table(bets, {"的中率", "回収率", "モデル勝率"}, {"点数", "的中"})}</div>
<h3>全出走馬の勝率（オッズ帯別）: モデルの勝率と実際の勝率が近いほど正確</h3>
<div class="wrap">{_html_table(cal, {"モデル勝率", "市場勝率", "実際の勝率", "全部買った回収率"}, {"頭数"})}</div>""")
    html.append("</body></html>")
    out = ROOT / "reports" / "arena_report.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(html), encoding="utf-8")
    print(f"レポート → {out}")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd, args = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
    {"run": lambda: cmd_run(args), "board": cmd_board, "duel": lambda: cmd_duel(args[0]),
     "promote": lambda: cmd_promote(args[0]), "final": lambda: cmd_final(args[0] if args else None), "report": cmd_report,
     "rescore": lambda: cmd_rescore(args)}[cmd]()


if __name__ == "__main__":
    main()
