"""Museの提案P0: レース全体で同じ値の特徴量（距離・頭数・先行馬の数）を、馬ごとの情報と掛け合わせた特徴量を足す（2026-12-08）。
足し算のモデルではレース全体で同じ値は打ち消し合って効かないので、「その条件のレースのときだけ値が入る」形にする
（条件に合わないレースでは空欄＝「値なし」の段になる）。使うのは発走前に分かる情報だけ。オッズ・人気は使わない。
出力: data/兵庫全/dataset_x.pkl、reports/兵庫全/feats_<グループ>.json（元の89個＋そのグループ）
"""
import json, os, sys
import numpy as np, pandas as pd
os.environ.setdefault("KEIBA_REGION", "兵庫全")
sys.path.insert(0, "scripts"); import region
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_pickle(region.DATA / "dataset.pkl")
base = json.load(open(os.path.join(ROOT, "reports", "兵庫", "m026_features.json"), encoding="utf-8"))
nan = np.nan
rel = (d["umaban"] - 1) / (d["n_horses"] - 1).clip(lower=1)      # 0=最内、1=大外
short, mid, long_ = d["distance"] <= 1230, d["distance"].between(1231, 1400), d["distance"] > 1400
front = d["mean3_pos_first_ratio"] <= 0.2                          # 先行馬（pace_n_front と同じ基準）
G = {
    "g1_枠と頭数": {
        "x_uma_rel": rel,                                           # 馬番を頭数で割った相対位置
        "x_uma_rel_short": rel.where(short), "x_uma_rel_mid": rel.where(mid), "x_uma_rel_long": rel.where(long_),
        "x_uma_rel_many": rel.where(d["n_horses"] >= 11), "x_uma_rel_few": rel.where(d["n_horses"] <= 9)},
    "g2_距離": {
        "x_dist_apt": d["fig_same_dist_mean"] - d["fig_mean3"],     # 今日の距離での指数 − 最近3走の指数
        "x_shorten_front": d["prev_pos_first_ratio"].where(d["dist_change"] < 0),   # 距離短縮のとき、前走の最初の位置
        "x_extend_front": d["prev_pos_first_ratio"].where(d["dist_change"] > 0),    # 距離延長のとき
        "x_fig_short": d["fig_mean3"].where(short), "x_fig_long": d["fig_mean3"].where(long_)},
    "g3_先行馬の数": {
        "x_front_rivals": (d["pace_n_front"] - 1).where(front),     # 自分が先行馬のとき、ほかの先行馬の数
        "x_closer_fronts": d["pace_n_front"].where(~front & d["mean3_pos_first_ratio"].notna()),   # 自分が先行馬でないとき、先行馬の数
        "x_pos_many_front": d["mean3_pos_first_ratio"].where(d["pace_n_front"] >= 3),
        "x_pos_few_front": d["mean3_pos_first_ratio"].where(d["pace_n_front"] <= 1)},
    "g4_上がりと距離": {
        "x_l3f_short": d["last3f_fig_mean3"].where(short), "x_l3f_mid": d["last3f_fig_mean3"].where(mid), "x_l3f_long": d["last3f_fig_mean3"].where(long_),
        "x_l3f_fastpace": d["last3f_fig_prev"].where(d["prev_pace_dev"] < 0),      # 前走の前半が速かったときの上がり
        "x_l3f_slowpace": d["last3f_fig_prev"].where(d["prev_pace_dev"] >= 0)},
}
for g, cols in G.items():
    for c, v in cols.items():
        d[c] = v.astype(float)
    json.dump(base + list(cols), open(os.path.join(ROOT, "reports", "兵庫全", f"feats_{g}.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(g, {c: round(float(d[c].notna().mean()), 3) for c in cols})
d.to_pickle(region.DATA / "dataset_x.pkl")
print("→ dataset_x.pkl", d.shape)
