"""古いデータの年ごとの欠け方（2026-12-09、Muse 069 §2・§3）。いまは園田・姫路だけ（history_all.db、1998〜2026）。
  ほかの12場は取得中（12/16〜17ごろ終わる）で、読み取り（parse）が済んでから同じ集計をする。
  出すもの: 年ごとのレース数、出走の行の欠け（単勝オッズ・上がり3F・馬体重・通過順・タイム）、レースの欠け（ラップ）、
            払戻の馬券の種類ごとに払戻があったレースの割合。
使い方（keiba_ai で）: python ../keiba_ai_other/scripts/old_missing.py 出力.csv
"""
import sys, sqlite3, pandas as pd
c = sqlite3.connect("data/history_all.db")
e = pd.read_sql("""select substr(r.date,1,4) 年, count(distinct r.race_id) レース数, count(*) 出走数,
  avg(case when e.win_odds is null or e.win_odds in ('', '---') then 1.0 else 0 end) 単勝オッズ欠け,
  avg(case when e.last3f is null or e.last3f = '' then 1.0 else 0 end) 上がり3F欠け,
  avg(case when e.body_weight is null or e.body_weight = '' then 1.0 else 0 end) 馬体重欠け,
  avg(case when e.passing is null or e.passing = '' then 1.0 else 0 end) 通過順欠け,
  avg(case when e.time is null or e.time = '' then 1.0 else 0 end) タイム欠け
  from races r join entries e on e.race_id = r.race_id group by 1""", c)
l = pd.read_sql("select substr(date,1,4) 年, avg(case when laps is null or laps = '' then 1.0 else 0 end) ラップ欠け from races group by 1", c)
p = pd.read_sql("select substr(r.date,1,4) 年, p.bet_type, count(distinct p.race_id) n from payouts p join races r on r.race_id = p.race_id group by 1, 2", c)
p = p.pivot(index="年", columns="bet_type", values="n").fillna(0)
t = e.merge(l, on="年").set_index("年"); p = p.div(t["レース数"], axis=0).round(2).add_prefix("払戻あり_")
t = t.join(p).reset_index(); t.iloc[:, 3:9] = t.iloc[:, 3:9].round(3)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40); print(t.to_string(index=False))
if len(sys.argv) > 1: t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
