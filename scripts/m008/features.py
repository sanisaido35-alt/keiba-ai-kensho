"""特徴量を作る。どの特徴量も「予測対象レースの前日までのデータ」と「そのレースの発走前情報」だけから計算する。

ルール:
    - 予測対象レースの res_ 列（レース後の情報）は使わない
    - 過去の集計は必ず「対象レースより前の日付」だけで行う（同じ日の別レースの結果も使わない）
    - 特徴量の列名は res_ で始めない
    これが守られているかは scripts/test_leak.py で自動チェックする。

現時点の特徴量は仕組みを動かすための暫定版。「走りの価値」はこの上に足していく。
前走着順は、市場と同じ見方に寄るのを避けるため意図的に入れていない。
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

PRIOR_K = 20        # 騎手・調教師の勝率を、騎乗数が少ないうちは全体平均に寄せる強さ
PRIOR_WIN = 0.10    # 全体平均の目安（約10頭立て）。データから計算すると未来が混ざるので固定値にする
PRIOR_TOP3 = 0.30
K_PACE = 0.5        # ペース補正の強さ（前半1000mあたり1秒速いペースを先頭で運んだら指数を+0.25）
K_WEIGHT = 0.08     # 斤量1kgあたりの補正（1000mあたりの秒）
# 相手関係を計算する特徴量（レース内の順位・最大との差・平均との差）
RELATIVE_COLS = ["fig_ewm", "fig_max5", "figadj_ewm", "figadj_max5", "last3f_fig_mean3",
                 "mean3_pos_first_ratio", "jockey_win_rate", "trainer_win_rate", "margin_over_class"]


def load(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    con = sqlite3.connect(db_path)
    race = pd.read_sql("SELECT * FROM race", con)
    run = pd.read_sql("SELECT * FROM run", con)
    con.close()
    return race, run


def class_group(cls: pd.Series, age_cond: pd.Series) -> pd.Series:
    c = cls.fillna("")
    a = age_cond.fillna("")
    g = np.select(
        [c.str.contains("重賞|交流"), a.str.startswith("サラ系２歳") | c.isin(["2歳", "認定", "初出"]),
         a.str.fullmatch(r"サラ系３歳") | (c == "3歳"),
         c.str.startswith("A"), c.str.startswith("B"), c.str.startswith("C")],
        ["S", "2歳", "3歳", "A", "B", "C"], default="他")
    return pd.Series(g, index=cls.index)


PAR_DAYS = 365
PAR_MIN_N = 8


def add_figures(race: pd.DataFrame, run: pd.DataFrame) -> pd.DataFrame:
    """1走ごとの「走りの価値」を計算して run に res_fig_* 列として足す（レース後の情報なので res_）。

    基準タイムは各日付について「その日より前の365日」の勝ちタイムだけで作る（未来を使わない）。
        res_fig_time    タイム指数。基準より1000mあたり何秒速いか（馬場差補正済み、大きいほど良い）
        res_fig_last3f  上がり3Fが完走馬の中央値より何秒速いか（大きいほど良い）
        res_pace_dev    そのレースの前半が基準より1000mあたり何秒遅かったか（プラス=スロー）
        res_variant     その日の馬場差（プラス=時計がかかる馬場）
    """
    rc = race.copy()
    rc["cg"] = class_group(rc["class"], rc["age_cond"])
    rc["d"] = pd.to_datetime(rc["date"])
    rc["dist"] = rc["distance"].astype(float)
    wins = rc.dropna(subset=["res_win_time"])

    base_par, class_par, front_par = {}, {}, {}
    for d in sorted(rc["d"].unique()):
        w = wins[(wins["d"] < d) & (wins["d"] >= d - pd.Timedelta(days=PAR_DAYS))]
        if w.empty:
            continue
        for (t, dist), s in w.groupby(["track", "dist"])["res_win_time"]:
            if len(s) >= PAR_MIN_N:
                base_par[(d, t, dist)] = s.median()
        for (t, dist, cg), s in w.groupby(["track", "dist", "cg"])["res_win_time"]:
            if len(s) >= PAR_MIN_N:
                class_par[(d, t, dist, cg)] = s.median()
        for (t, dist, cg), s in w.dropna(subset=["res_front_time"]).groupby(["track", "dist", "cg"])["res_front_time"]:
            if len(s) >= PAR_MIN_N:
                front_par[(d, t, dist, cg)] = s.median()

    keys3 = list(zip(rc["d"], rc["track"], rc["dist"]))
    keys4 = list(zip(rc["d"], rc["track"], rc["dist"], rc["cg"]))
    rc["base_par"] = [base_par.get(k, np.nan) for k in keys3]
    rc["class_par"] = [class_par.get(k4, base_par.get(k3, np.nan)) for k3, k4 in zip(keys3, keys4)]
    rc["front_par"] = [front_par.get(k, np.nan) for k in keys4]
    per1000 = 1000 / rc["dist"]
    rc["dev"] = (rc["res_win_time"] - rc["class_par"]) * per1000
    # 馬場差: その日・その場の全レースのズレの中央値（3レース以上あるときだけ）
    grp = rc.groupby(["date", "track"])["dev"]
    rc["res_variant"] = grp.transform("median").where(grp.transform("count") >= 3)
    rc["res_pace_dev"] = ((rc["res_front_time"] - rc["front_par"]) * 1000 / (rc["dist"] - 600)
                          - rc["res_variant"].fillna(0))

    out = run.drop(columns=[c for c in run.columns if c.startswith("res_fig_")
                            or c in ("res_variant", "res_pace_dev")], errors="ignore")
    # 今日のクラスの水準（発走前に分かる: 基準タイムは過去365日だけで作っている）。大きいほど強いクラス
    rc["class_level"] = -(rc["class_par"] - rc["base_par"]) * per1000
    out = out.drop(columns=["class_level"], errors="ignore")
    out = out.merge(rc[["race_id", "base_par", "class_level", "res_variant", "res_pace_dev"]], on="race_id", how="left")
    dist = out["race_id"].map(rc.set_index("race_id")["dist"])
    out["res_fig_time"] = -((out["res_time"] - out["base_par"]) * 1000 / dist - out["res_variant"].fillna(0))
    fin = out["res_status"] == "完走"
    med3f = out[fin].groupby("race_id")["res_last3f"].median()
    out["res_fig_last3f"] = out["race_id"].map(med3f) - out["res_last3f"]
    return out.drop(columns=["base_par"])


def _horse_history(r: pd.DataFrame) -> pd.DataFrame:
    """馬ごとの過去走から作る特徴量。shift(1)で必ず自分より前の走だけを見る。"""
    ran = r[r["res_status"].isin(["完走", "中止"]) | r["res_status"].isna()].copy()
    ran = ran.sort_values(["horse_id", "post_dt", "race_id"])
    g = ran.groupby("horse_id", sort=False)

    def prev(col, n=1):
        return g[col].shift(n)

    def roll(col, window, fn="mean"):
        return g[col].transform(lambda s: getattr(s.shift(1).rolling(window, min_periods=1), fn)())

    ran["field"] = ran.groupby("race_id")["umaban"].transform("count")
    ran["res_last3f_rank_ratio"] = (ran["res_last3f_rank"] - 1) / (ran["res_n_finished"] - 1).clip(lower=1)
    ran["res_pos_last_ratio"] = (ran["res_pos_last"] - 1) / (ran["field"] - 1).clip(lower=1)
    ran["res_pos_gain"] = (ran["res_pos_last"] - ran["res_pos_first"]) / ran["field"]

    out = pd.DataFrame(index=ran.index)
    out["n_prev_runs"] = g.cumcount()
    out["days_since_prev"] = (pd.to_datetime(ran["date"]) - pd.to_datetime(prev("date"))).dt.days
    out["dist_change"] = ran["distance"] - prev("distance")
    out["prev_time_diff"] = prev("res_time_diff")
    out["prev_last3f_rank_ratio"] = prev("res_last3f_rank_ratio")
    out["prev_pos_last_ratio"] = prev("res_pos_last_ratio")
    out["prev_pos_gain"] = prev("res_pos_gain")
    out["mean3_time_diff"] = roll("res_time_diff", 3)
    out["best5_time_diff"] = roll("res_time_diff", 5, "min")
    out["mean3_last3f_rank_ratio"] = roll("res_last3f_rank_ratio", 3)
    out["mean3_pos_last_ratio"] = roll("res_pos_last_ratio", 3)
    # --- 走りの価値（タイム指数など）の積み重ね = 馬の能力の推定 ---
    ran["res_pos_first_ratio"] = (ran["res_pos_first"] - 1) / (ran["field"] - 1).clip(lower=1)
    ran["res_pace_flatter"] = ran["res_pace_dev"] * (0.5 - ran["res_pos_first_ratio"])
    out["fig_prev"] = prev("res_fig_time")
    out["fig_mean3"] = roll("res_fig_time", 3)
    out["fig_max5"] = roll("res_fig_time", 5, "max")
    out["fig_std5"] = roll("res_fig_time", 5, "std")
    out["fig_ewm"] = g["res_fig_time"].transform(lambda s: s.shift(1).ewm(halflife=2, ignore_na=True).mean())
    out["fig_n"] = g["res_fig_time"].transform(lambda s: s.shift(1).notna().cumsum())
    out["fig_trend"] = out["fig_prev"] - out["fig_mean3"]
    out["fig_same_dist_mean"] = ran.groupby(["horse_id", "distance"], sort=False)["res_fig_time"].transform(
        lambda s: s.shift(1).expanding().mean())
    out["last3f_fig_prev"] = prev("res_fig_last3f")
    out["last3f_fig_mean3"] = roll("res_fig_last3f", 3)
    out["prev_pace_dev"] = prev("res_pace_dev")
    out["prev_pace_flatter"] = prev("res_pace_flatter")    # プラス=スローを前で運んだ（指数が実力以上に出ている可能性）
    out["prev_pos_first_ratio"] = prev("res_pos_first_ratio")
    out["mean3_pos_first_ratio"] = roll("res_pos_first_ratio", 3)

    # --- v2: ペース・斤量で補正した指数 ---
    # ハイペースを前で運んだ馬・重い斤量を背負った馬は、指数が実力より低く出るので足し戻す
    ran["res_fig_adj"] = (ran["res_fig_time"]
                          - K_PACE * ran["res_pace_dev"].fillna(0) * (0.5 - ran["res_pos_first_ratio"].fillna(0.5))
                          + K_WEIGHT * (ran["weight_carried"] - 55))
    out["figadj_prev"] = prev("res_fig_adj")
    out["figadj_mean3"] = roll("res_fig_adj", 3)
    out["figadj_max5"] = roll("res_fig_adj", 5, "max")
    out["figadj_ewm"] = g["res_fig_adj"].transform(lambda s: s.shift(1).ewm(halflife=2, ignore_na=True).mean())
    out["fig_max_all"] = g["res_fig_time"].transform(lambda s: s.shift(1).expanding().max())

    # --- v2: クラスの昇級・降級 ---
    out["prev_class_level"] = prev("class_level")
    out["class_change"] = ran["class_level"] - out["prev_class_level"]     # プラス=昇級

    # --- v2: 斤量・騎手の変化 ---
    out["weight_change"] = ran["weight_carried"] - prev("weight_carried")
    out["jockey_changed"] = (prev("jockey_id") != ran["jockey_id"]).astype(float).where(prev("jockey_id").notna())

    # --- v2: 条件別の適性（その条件での過去の平均指数） ---
    heavy = ran["going"].isin(["重", "不"])
    ran["_fig_heavy"] = ran["res_fig_time"].where(heavy)
    ran["_fig_light"] = ran["res_fig_time"].where(~heavy)
    out["fig_heavy_mean"] = g["_fig_heavy"].transform(lambda s: s.shift(1).expanding().mean())
    out["fig_light_mean"] = g["_fig_light"].transform(lambda s: s.shift(1).expanding().mean())
    out["going_aptitude"] = np.where(heavy, out["fig_heavy_mean"] - out["fig_light_mean"],
                                     out["fig_light_mean"] - out["fig_heavy_mean"])
    out["fig_same_track_mean"] = ran.groupby(["horse_id", "track"], sort=False)["res_fig_time"].transform(
        lambda s: s.shift(1).expanding().mean())
    band = pd.cut(ran["distance"].astype(float), [0, 1000, 1300, 1600, 9999], labels=["超短", "短", "中", "長"])
    out["fig_same_band_mean"] = ran.assign(_b=band).groupby(["horse_id", "_b"], sort=False, observed=True)[
        "res_fig_time"].transform(lambda s: s.shift(1).expanding().mean())

    # --- v2: 休み明けから何走目か ---
    gap = out["days_since_prev"].isna() | (out["days_since_prev"] > 60)
    seg = gap.groupby(ran["horse_id"]).cumsum()
    out["runs_since_layoff"] = ran.assign(_s=seg.values).groupby(["horse_id", "_s"]).cumcount()

    # --- v4: AIが高く見積もりがちな馬（キャリアの長さ・衰え・距離の苦手）。列名は wk_ で始める ---
    ran["_win"] = (ran["res_finish"] == 1).astype(float)
    ran["_t3"] = (ran["res_finish"] <= 3).astype(float)
    n_before = g.cumcount()
    w_before = g["_win"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    t_before = g["_t3"].transform(lambda s: s.shift(1).fillna(0).cumsum())
    out["wk_career_win_rate"] = (w_before + 0.1 * 5) / (n_before + 5)
    out["wk_career_top3_rate"] = (t_before + 0.3 * 5) / (n_before + 5)
    for col, name in [("_win", "win"), ("_t3", "top3")]:
        k = g[col].transform(lambda s: s.shift(1).fillna(0).cumsum())      # 何回目の勝ち（3着内）の後か
        idx = ran.assign(_k=k.values).groupby(["horse_id", "_k"], sort=False).cumcount()
        out[f"wk_runs_since_{name}"] = np.where(k > 0, idx + 1, n_before + 1)   # 一度もなければデビューから数える
    fig_all = g["res_fig_time"].transform(lambda s: s.shift(1).expanding().mean())
    fig_old = g["res_fig_time"].transform(lambda s: s.shift(4).rolling(7, min_periods=2).mean())   # 4〜10走前
    out["wk_recent_vs_career"] = out["fig_mean3"] - fig_all
    out["wk_decline"] = out["fig_mean3"] - fig_old
    out["wk_runs_per_age"] = n_before / ran["age"].clip(lower=2)
    bg = ran.assign(_b=band).groupby(["horse_id", "_b"], sort=False, observed=True)
    out["wk_band_n"] = bg.cumcount()
    out["wk_band_win_rate"] = (bg["_win"].transform(lambda s: s.shift(1).fillna(0).cumsum()) + 0.1 * 3) / (out["wk_band_n"] + 3)
    out["wk_band_vs_all"] = out["fig_same_band_mean"] - fig_all
    out["wk_band_vs_best"] = out["fig_same_band_mean"] - out["fig_max_all"]

    out["prev_track_same"] = (prev("track") == ran["track"]).astype(float).where(prev("track").notna())
    out["prev_aff_other"] = (prev("trainer_aff") != "兵庫").astype(float).where(prev("trainer_aff").notna())
    return out


def _entity_rates(r: pd.DataFrame, key: str, name: str) -> pd.DataFrame:
    """騎手・調教師の、対象日の前日までの勝率・3着内率。"""
    ran = r[r["res_status"] == "完走"]
    daily = ran.groupby([key, "date"]).agg(
        n=("res_finish", "size"),
        w=("res_finish", lambda s: (s == 1).sum()),
        t3=("res_finish", lambda s: (s <= 3).sum()),
    ).reset_index().sort_values([key, "date"])
    gd = daily.groupby(key)
    daily["nb"], daily["wb"], daily["tb"] = gd["n"].cumsum(), gd["w"].cumsum(), gd["t3"].cumsum()
    daily["d"] = pd.to_datetime(daily["date"])
    # 対象日より「前」の日の累計を当てる（allow_exact_matches=False で当日を除外）
    q = r[[key, "date"]].copy()
    q["d"] = pd.to_datetime(q["date"])
    q["_i"] = np.arange(len(q))
    m = pd.merge_asof(q.sort_values("d"), daily.sort_values("d")[[key, "d", "nb", "wb", "tb"]],
                      on="d", by=key, allow_exact_matches=False)
    m = m.sort_values("_i").fillna({"nb": 0, "wb": 0, "tb": 0})
    out = pd.DataFrame(index=r.index)
    out[f"{name}_n_before"] = m["nb"].values
    out[f"{name}_win_rate"] = ((m["wb"] + PRIOR_WIN * PRIOR_K) / (m["nb"] + PRIOR_K)).values
    out[f"{name}_top3_rate"] = ((m["tb"] + PRIOR_TOP3 * PRIOR_K) / (m["nb"] + PRIOR_K)).values
    return out


def build_features(race: pd.DataFrame, run: pd.DataFrame) -> pd.DataFrame:
    """出走する各馬（取消・除外を除く）について特徴量を返す。キーは race_id, horse_id。"""
    r = add_figures(race, run).merge(
        race[["race_id", "post_dt", "track", "distance", "going", "class", "n_horses", "race_no"]],
        on="race_id", how="left",
    ).reset_index(drop=True)
    # 取消・除外の馬は過去走にも相手関係にも入れない（走っていないので）
    r = r[r["status"] == "出走"].reset_index(drop=True)

    hist = _horse_history(r)
    jk = _entity_rates(r, "jockey_id", "jockey")
    tr = _entity_rates(r, "trainer_id", "trainer")

    f = r[["race_id", "horse_id", "date", "umaban", "waku", "age", "weight_carried",
           "body_weight", "body_weight_diff", "distance", "n_horses"]].copy()
    f["is_female"] = (r["sex"] == "牝").astype(int)
    f["is_himeji"] = (r["track"] == "姫路").astype(int)
    f["going_code"] = r["going"].map({"良": 0, "稍": 1, "重": 2, "不": 3})
    f["aff_other"] = (r["trainer_aff"] != "兵庫").astype(int)
    f["class_level"] = r["class_level"]
    f = f.join(hist).join(jk).join(tr)
    f["first_run_here"] = (f["n_prev_runs"].isna() | (f["n_prev_runs"] == 0)).astype(int)

    # --- v2: 今日のクラスに対する能力の余裕 ---
    f["margin_over_class"] = f["fig_ewm"] - f["class_level"]
    f["figadj_margin_over_class"] = f["figadj_ewm"] - f["class_level"]

    # --- v2: 騎手の格の変化（前走の騎手と比べて） ---
    f = f.sort_values(["horse_id", "date", "race_id"])
    f["jockey_rate_change"] = f["jockey_win_rate"] - f.groupby("horse_id")["jockey_win_rate"].shift(1)
    f = f.sort_index()

    # --- v2: 相手関係（同じレースの出走馬の中での位置づけ） ---
    gr = f.groupby("race_id")
    for c in RELATIVE_COLS:
        f[f"rel_{c}_rank"] = gr[c].rank(ascending=False, method="min", pct=True)
        f[f"rel_{c}_vs_max"] = f[c] - gr[c].transform("max")
        f[f"rel_{c}_vs_mean"] = f[c] - gr[c].transform("mean")

    # --- v2: 展開予想（今日のメンバーの先行力） ---
    pf = f["mean3_pos_first_ratio"]
    f["pace_front_rank"] = gr["mean3_pos_first_ratio"].rank(method="min")
    f["pace_n_front"] = (pf <= 0.2).groupby(f["race_id"]).transform("sum")
    second = gr["mean3_pos_first_ratio"].transform(lambda s: s.nsmallest(2).iloc[-1] if s.notna().sum() >= 2 else np.nan)
    f["pace_lone_speed"] = ((f["pace_front_rank"] == 1) & (second - pf > 0.15)).astype(int)
    f["pace_inner_front"] = ((f["pace_front_rank"] <= 2) & (f["waku"] <= 3)).astype(int)
    f["pace_field_front_mean"] = gr["mean3_pos_first_ratio"].transform(lambda s: s.nsmallest(3).mean())

    f = _distortion_features(f, r)
    f = _race_level_features(f, r)
    f = _other_track_features(f)
    f = _blood_features(f, r)

    f = f.reset_index(drop=True)
    assert not any(c.startswith("res_") for c in f.columns), "特徴量に res_ 列が混ざっている"
    return f


def _situational_rate(r: pd.DataFrame, key: str, sit: pd.Series, k: int = 10) -> tuple[pd.Series, pd.Series]:
    """調教師ごとの「その状況での勝率 − 全体の勝率」。対象日より前の日の結果だけで集計する。"""
    x = pd.DataFrame({"k": r[key].values, "date": r["date"].values,
                      "w": (r["res_finish"] == 1).astype(int).values, "s": sit.astype(int).values}, index=r.index)
    x["ws"] = x["w"] * x["s"]
    daily = x.groupby(["k", "date"]).agg(n=("w", "size"), w=("w", "sum"), ns=("s", "sum"), ws=("ws", "sum"))
    before = (daily.groupby(level=0).cumsum() - daily).add_prefix("b_").reset_index()   # 当日を含めない
    m = x[["k", "date"]].reset_index().merge(before, on=["k", "date"], how="left").set_index("index")
    overall = (m["b_w"] + PRIOR_WIN * PRIOR_K) / (m["b_n"] + PRIOR_K)
    rate = (m["b_ws"] + overall * k) / (m["b_ns"] + k)
    return (rate - overall).reindex(r.index), m["b_ns"].reindex(r.index)


def _distortion_features(f: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """v3: 歪み調査（factor_scan2）で市場が値付けを誤っていたファクター。列名は dz_ で始める。"""
    # 今日のメンバーの強さ（出走馬の発走前指数 上位5頭平均）
    lvl = f.groupby("race_id")["fig_ewm"].apply(lambda s: s.nlargest(5).mean())
    f["dz_field_level"] = f["race_id"].map(lvl)

    order = f.assign(_pd=r["post_dt"].values, _fin=r["res_finish"].values, _n=r["n_horses"].values,
                     _bw=f["body_weight"]).sort_values(["horse_id", "_pd", "race_id"])
    g = order.groupby("horse_id", sort=False)
    prev_race = g["race_id"].shift(1)
    prev_fin = g["_fin"].shift(1)                       # 前走の着順（過去の結果なので使ってよい）
    prev_n = g["_n"].shift(1)
    o = pd.DataFrame(index=order.index)
    o["dz_prev_field_level"] = prev_race.map(lvl)
    o["dz_mean3_field_level"] = order.assign(_l=o["dz_prev_field_level"]).groupby("horse_id", sort=False)["_l"] \
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    o["dz_prev_waku"] = g["waku"].shift(1)
    o["_prev_top3"] = (prev_fin <= 3).astype(float).where(prev_fin.notna())
    o["_prev_bad"] = (prev_fin >= 5).astype(float).where(prev_fin.notna())
    o["dz_prev_inner_bad"] = ((o["dz_prev_waku"] <= 2) & (prev_fin >= 4)).astype(float).where(prev_fin.notna())
    pfr = order["prev_pos_first_ratio"]
    o["dz_pos_vs_usual_prev"] = pfr - g["prev_pos_first_ratio"].transform(
        lambda s: s.shift(1).rolling(3, min_periods=2).mean())          # プラス=前走はいつもより後ろから
    o["dz_prev_interval"] = g["days_since_prev"].shift(1)
    o["dz_bw_vs3"] = order["_bw"] - g["_bw"].transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
    bwd = order["body_weight_diff"]
    o["dz_bw_down3"] = ((bwd < 0) & (g["body_weight_diff"].shift(1) < 0) & (g["body_weight_diff"].shift(2) < 0)).astype(int)
    f = f.join(o)

    f["dz_level_drop"] = f["dz_prev_field_level"] - f["dz_field_level"]        # プラス=前走より相手が弱い
    f["dz_level_drop3"] = f["dz_mean3_field_level"] - f["dz_field_level"]
    f["dz_fig_vs_field"] = f["fig_ewm"] - f["dz_field_level"]
    f["dz_top3_x_drop"] = f["_prev_top3"] * f["dz_level_drop"]                 # 前走好走だが相手が変わる
    f["dz_bad_x_drop"] = f["_prev_bad"] * f["dz_level_drop"]                   # 前走凡走だが相手が楽になる
    f["dz_drop_x_jockey_up"] = f["dz_level_drop"] * f["jockey_rate_change"]
    f["dz_layoff"] = (f["days_since_prev"] >= 42).astype(int)
    f["dz_second_up"] = ((f["dz_prev_interval"] >= 42) & (f["days_since_prev"] < 42)).astype(int)
    f["dz_layoff_x_bw"] = (f["days_since_prev"] >= 56).astype(int) * f["dz_bw_vs3"]
    f["dz_tighten"] = ((f["days_since_prev"] <= 21) & (f["days_since_prev"] <= 0.6 * f["dz_prev_interval"])).astype(int)
    f["dz_peak_gap"] = f["fig_max_all"] - f["fig_ewm"]
    f["dz_shorten_x_pos"] = (f["dist_change"] <= -100).astype(int) * f["dz_pos_vs_usual_prev"]

    # 厩舎の状況別成績（休み明け・叩き2走目・距離変更）
    sits = {"layoff": f["dz_layoff"], "second": f["dz_second_up"], "distchg": (f["dist_change"].abs() >= 100)}
    for name, s in sits.items():
        rate, n = _situational_rate(r.assign(trainer_id=r["trainer_id"]), "trainer_id", s.reindex(r.index).fillna(0))
        f[f"dz_tr_{name}_rate"] = rate.values
        f[f"dz_tr_{name}_now"] = rate.values * s.astype(int).values       # 今回その状況のときだけ効く版
    return f.drop(columns=["_prev_top3", "_prev_bad"])


def _race_level_features(f: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """v6: 後から分かるレースレベル。前走・2走前・3走前のレースで一緒に走った相手が、その後の次走でどうだったか。
    使うのは「相手の次走が今日より前の日付」のものだけ（当日・未来の次走は使わない）。列名は rl_。
        win/top3   相手の次走の勝率・3着内率（少ないうちは平均に寄せる）
        td         相手の次走の着差（秒、3秒で頭打ち。小さいほど強いレース）
        figup      相手の次走の指数 − その相手のいつもの指数（プラス=次走で走った＝レースが強かった）
        behind_win 自分より後ろだった相手のうち、次走で勝った頭数（3着内は behind_top3）
        implied_td 着差込みの換算: 自分の着差 − 相手の着差 + 相手の次走の着差 の平均
                   （強い相手に0.4秒差なら、その相手の次走に置き換えても小さい着差で走れた計算になる）
    """
    td = r["res_time_diff"].clip(lower=0, upper=3)
    x = pd.DataFrame({"race_id": r["race_id"].values, "horse_id": r["horse_id"].values, "date": r["date"].values,
                      "pd": r["post_dt"].values, "fin": r["res_finish"].values, "td": td.values,
                      "figup": (r["res_fig_time"] - f["fig_ewm"]).values}, index=r.index)
    x = x.sort_values(["horse_id", "pd", "race_id"])
    g = x.groupby("horse_id", sort=False)
    # 相手の「次走」の結果（イベントの日付 = 次走の日付）
    ev = pd.DataFrame({"R": x["race_id"], "rival": x["horse_id"], "finR": x["fin"], "tdR": x["td"],
                       "edate": g["date"].shift(-1), "nwin": (g["fin"].shift(-1) == 1).astype(float),
                       "ntop3": (g["fin"].shift(-1) <= 3).astype(float), "ntd": g["td"].shift(-1),
                       "nfigup": g["figup"].shift(-1), "nfin": g["fin"].shift(-1)})
    ev = ev[ev["edate"].notna() & ev["nfin"].notna()].drop(columns="nfin")
    out = pd.DataFrame(index=f.index)
    for k, tag in [(1, "prev"), (2, "prev2"), (3, "prev3")]:
        q = pd.DataFrame({"_i": x.index, "me": x["horse_id"], "D": x["date"], "R": g["race_id"].shift(k),
                          "myfin": g["fin"].shift(k), "mytd": g["td"].shift(k)}).dropna(subset=["R"])
        m = q.merge(ev, on="R", how="inner")
        m = m[(m["rival"] != m["me"]) & (m["edate"] < m["D"])]
        m["behind"] = (m["finR"] > m["myfin"]).astype(float)
        m["bwin"] = m["behind"] * m["nwin"]
        m["btop3"] = m["behind"] * m["ntop3"]
        m["impl"] = m["mytd"] - m["tdR"] + m["ntd"]
        a = m.groupby("_i").agg(n=("nwin", "size"), w=("nwin", "sum"), t3=("ntop3", "sum"), td=("ntd", "mean"),
                                figup=("nfigup", "mean"), bwin=("bwin", "sum"), btop3=("btop3", "sum"),
                                impl=("impl", "mean"))
        a = a.reindex(f.index)
        n = a["n"].fillna(0)
        out[f"rl_{tag}_n"] = n
        out[f"rl_{tag}_win"] = (a["w"].fillna(0) + PRIOR_WIN * 3) / (n + 3)
        out[f"rl_{tag}_top3"] = (a["t3"].fillna(0) + PRIOR_TOP3 * 3) / (n + 3)
        out[f"rl_{tag}_td"] = a["td"]
        out[f"rl_{tag}_figup"] = a["figup"]
        out[f"rl_{tag}_behind_win"] = a["bwin"].where(n > 0)
        out[f"rl_{tag}_behind_top3"] = a["btop3"].where(n > 0)
        out[f"rl_{tag}_implied_td"] = a["impl"]
    for c in ["win", "td", "figup", "implied_td"]:
        out[f"rl_mean3_{c}"] = out[[f"rl_{t}_{c}" for t in ["prev", "prev2", "prev3"]]].mean(axis=1)
    out["rl_best3_implied_td"] = out[[f"rl_{t}_implied_td" for t in ["prev", "prev2", "prev3"]]].min(axis=1)
    f = f.join(out)
    # 今日のメンバーの中での位置づけ（換算着差が小さいほど上）
    gr = f.groupby("race_id")["rl_mean3_implied_td"]
    f["rl_implied_vs_best"] = f["rl_mean3_implied_td"] - gr.transform("min")
    f["rl_implied_rank"] = gr.rank(method="min", pct=True)
    return f


LOCAL = ["園田", "姫路"]


def _asof(f, table, cols):
    """各出走について、その日より「前」の最後の行の値を当てる（当日以降は使わない）。"""
    q = f[["horse_id", "date"]].assign(_d=pd.to_datetime(f["date"]), _i=np.arange(len(f)))
    t = table.assign(_d=pd.to_datetime(table["date"])).sort_values("_d")[["horse_id", "_d", *cols]]
    m = pd.merge_asof(q.sort_values("_d"), t, on="_d", by="horse_id", allow_exact_matches=False)
    return m.sort_values("_i")[cols].set_axis(f.index)


def _other_track_features(f: pd.DataFrame) -> pd.DataFrame:
    """v5: 他場・JRAを含む全成績（data/horse_hist.pkl）から。列名は ot_（他場・JRA）と all_（全競馬場）。
    オッズ・人気は表に入れていない。レース当日より前の走だけを使う。"""
    path = Path(__file__).resolve().parent.parent / "data" / "horse_hist.pkl"
    if not path.exists():
        return f
    h = pd.read_pickle(path)
    h = h[h["date"] < f["date"].max()]          # データの最終日より後の走は使わない（リーク検査で日付を切ったときと揃える）
    h = h.sort_values(["horse_id", "date"]).copy()
    h["_win"] = (h["finish"] == 1).astype(float)
    h["_t3"] = (h["finish"] <= 3).astype(float)
    h["_fr"] = (h["finish"] - 1) / (h["n_field"] - 1).clip(lower=1)
    g = h.groupby("horse_id", sort=False)
    h["all_n"] = g.cumcount() + 1
    h["all_w"] = g["_win"].cumsum()
    h["all_t3"] = g["_t3"].cumsum()
    h["all_prize"] = g["prize"].cumsum()
    o = h[~h["venue"].isin(LOCAL)].copy()
    go = o.groupby("horse_id", sort=False)
    o["ot_n"] = go.cumcount() + 1
    o["ot_w"] = go["_win"].cumsum()
    o["ot_t3"] = go["_t3"].cumsum()
    o["ot_jra_n"] = go["is_jra"].cumsum()
    o["ot_prize"] = go["prize"].cumsum()
    o["ot_best_margin"] = go["margin"].cummin()
    o["ot_mean3_margin"] = go["margin"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    o["ot_last_fr"] = o["_fr"]
    o["ot_last_margin"] = o["margin"]
    o["ot_last_jra"] = o["is_jra"].astype(float)
    o["ot_last_date"] = pd.to_datetime(o["date"])
    o["all_n_at_ot"] = o["all_n"]
    a = _asof(f, h, ["all_n", "all_w", "all_t3", "all_prize"])
    b = _asof(f, o, ["ot_n", "ot_w", "ot_t3", "ot_jra_n", "ot_prize", "ot_best_margin", "ot_mean3_margin",
                     "ot_last_fr", "ot_last_margin", "ot_last_jra", "ot_last_date", "all_n_at_ot"])
    f["all_n_runs"] = a["all_n"].fillna(0)
    f["all_win_rate"] = (a["all_w"].fillna(0) + 0.1 * 5) / (f["all_n_runs"] + 5)
    f["all_top3_rate"] = (a["all_t3"].fillna(0) + 0.3 * 5) / (f["all_n_runs"] + 5)
    f["all_prize_per_run"] = a["all_prize"].fillna(0) / f["all_n_runs"].clip(lower=1)
    f["ot_n_runs"] = b["ot_n"].fillna(0)
    f["ot_jra_runs"] = b["ot_jra_n"].fillna(0)
    f["ot_share"] = f["ot_n_runs"] / f["all_n_runs"].clip(lower=1)
    f["ot_win_rate"] = (b["ot_w"].fillna(0) + 0.1 * 5) / (f["ot_n_runs"] + 5)
    f["ot_top3_rate"] = (b["ot_t3"].fillna(0) + 0.3 * 5) / (f["ot_n_runs"] + 5)
    f["ot_prize_per_run"] = b["ot_prize"] / f["ot_n_runs"].where(f["ot_n_runs"] > 0)
    for c in ["ot_best_margin", "ot_mean3_margin", "ot_last_fr", "ot_last_margin", "ot_last_jra"]:
        f[c] = b[c]
    f["ot_days_since"] = (pd.to_datetime(f["date"]) - b["ot_last_date"]).dt.days
    f["ot_local_runs_since"] = a["all_n"] - b["all_n_at_ot"]          # 他場から来て何走目か（0=転入初戦）
    f["ot_transfer_first"] = (f["ot_local_runs_since"] == 0).astype(int)
    return f


def _blood_features(f: pd.DataFrame, r: pd.DataFrame) -> pd.DataFrame:
    """v5: 父・母父（data/horse_ped.pkl）。園田・姫路での産駒の成績を、その日より前の分だけで計算する。列名は bl_。"""
    path = Path(__file__).resolve().parent.parent / "data" / "horse_ped.pkl"
    if not path.exists():
        return f
    ped = pd.read_pickle(path).drop_duplicates("horse_id").set_index("horse_id")
    band = pd.cut(r["distance"].astype(float), [0, 1000, 1300, 1600, 9999], labels=["超短", "短", "中", "長"]).astype(str)
    heavy = r["going"].isin(["重", "不"]).map({True: "重", False: "軽"})
    rr = r.assign(sire_id=r["horse_id"].map(ped["sire_id"]).fillna("?"),
                  bms_id=r["horse_id"].map(ped["bms_id"]).fillna("?"))
    rr["sire_band"] = rr["sire_id"] + "_" + band
    rr["sire_going"] = rr["sire_id"] + "_" + heavy
    rr["sire_age"] = rr["sire_id"] + "_" + rr["age"].clip(upper=5).astype(str)
    for key, name in [("sire_id", "sire"), ("bms_id", "bms"), ("sire_band", "sire_band"),
                      ("sire_going", "sire_going"), ("sire_age", "sire_age")]:
        e = _entity_rates(rr, key, name)
        unknown = rr[key].str.startswith("?")
        for c in e.columns:
            f[f"bl_{c}"] = e[c].where(~unknown).values
    f["bl_sire_band_vs_all"] = f["bl_sire_band_win_rate"] - f["bl_sire_win_rate"]
    f["bl_sire_going_vs_all"] = f["bl_sire_going_win_rate"] - f["bl_sire_win_rate"]
    return f


FEATURE_KEYS = ["race_id", "horse_id", "date"]

# 闘技場でモデルごとにオン・オフする特徴量グループ。列名の前方一致・完全一致で決める
FEATURE_GROUPS = {
    "base": ["umaban", "waku", "age", "weight_carried", "body_weight", "body_weight_diff", "distance",
             "n_horses", "is_female", "is_himeji", "going_code", "aff_other", "first_run_here",
             "n_prev_runs", "days_since_prev", "dist_change", "prev_track_same", "prev_aff_other"],
    "time_diff": ["prev_time_diff", "mean3_time_diff", "best5_time_diff"],
    "position": ["prev_last3f_rank_ratio", "prev_pos_last_ratio", "prev_pos_gain", "mean3_last3f_rank_ratio",
                 "mean3_pos_last_ratio", "prev_pos_first_ratio", "mean3_pos_first_ratio"],
    "figure": ["fig_prev", "fig_mean3", "fig_max5", "fig_std5", "fig_ewm", "fig_n", "fig_trend",
               "fig_same_dist_mean", "fig_max_all", "last3f_fig_prev", "last3f_fig_mean3"],
    "pace_hist": ["prev_pace_dev", "prev_pace_flatter"],
    "figadj": ["figadj_prev", "figadj_mean3", "figadj_max5", "figadj_ewm"],
    "class": ["class_level", "prev_class_level", "class_change", "margin_over_class", "figadj_margin_over_class"],
    "change": ["weight_change", "jockey_changed", "jockey_rate_change", "runs_since_layoff"],
    "aptitude": ["fig_heavy_mean", "fig_light_mean", "going_aptitude", "fig_same_track_mean", "fig_same_band_mean"],
    "people": ["jockey_n_before", "jockey_win_rate", "jockey_top3_rate",
               "trainer_n_before", "trainer_win_rate", "trainer_top3_rate"],
    "relative": ["rel_"],
    "pace_pred": ["pace_"],
    "distort": ["dz_"],
    "weak": ["wk_"],
    "other": ["ot_", "all_"],
    "blood": ["bl_"],
    "racelevel": ["rl_"],
}


def feature_columns(f: pd.DataFrame, groups: list[str] | None = None) -> list[str]:
    cols = [c for c in f.columns if c not in FEATURE_KEYS and not c.startswith(("res_", "y_"))]
    if groups is None:
        return cols
    pats = [p for g in groups for p in FEATURE_GROUPS[g]]
    return [c for c in cols if any(c == p or (p.endswith("_") and c.startswith(p)) for p in pats)]
