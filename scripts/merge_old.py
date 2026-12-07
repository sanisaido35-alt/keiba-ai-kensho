"""古いレース（history_old.db、1998〜2016-11）と今のレース（history.db、2016-11〜）を1つにつなぐ → data/history_all.db
2026-11-29。

騎手・調教師の番号をそろえる:
  netkeiba では同じ人に2つの番号が付いていることがある（例: 南弘樹 = "05756" と "a02d7"）。今の history.db の中でも、
  騎乗の約35%がこういう人のもので、番号ごとに成績を数えると1人の成績が2つに割れていた（乗り替わりの判定もずれる）。
  → 名前ごとに、"a" で始まらない番号がちょうど1つある人は、全部その番号にそろえる。
     "a" 以外の番号が2つ以上ある名前（同姓同名の別人かもしれない）はそのまま。
  調教師の名前は先頭の所属（"兵庫 " など）を外して比べる。
付け替えた一覧: reports/id_merge.csv
使い方: .venv\\Scripts\\python.exe scripts\\merge_old.py
"""
import shutil
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
NEW, OLD, ALL = ROOT / "data" / "history.db", ROOT / "data" / "history_old.db", ROOT / "data" / "history_all.db"


def main():
    if ALL.exists():
        ALL.unlink()
    shutil.copy(NEW, ALL)
    con = sqlite3.connect(ALL)
    con.execute(f"ATTACH DATABASE '{OLD}' AS old")
    n_new = con.execute("SELECT COUNT(*) FROM races").fetchone()[0]
    con.execute("INSERT OR IGNORE INTO races SELECT * FROM old.races WHERE race_id NOT IN (SELECT race_id FROM races)")
    con.execute("INSERT INTO entries SELECT * FROM old.entries WHERE race_id NOT IN (SELECT race_id FROM main.entries)")
    con.execute("INSERT INTO payouts SELECT * FROM old.payouts WHERE race_id NOT IN (SELECT race_id FROM main.payouts)")
    con.commit()
    n_all = con.execute("SELECT COUNT(*) FROM races").fetchone()[0]
    e = pd.read_sql("SELECT rowid AS rid_, jockey, jockey_id, trainer, trainer_id FROM entries", con)
    e["tname"] = e["trainer"].fillna("").str.split(n=1).str[-1]
    logs = []
    for who, name_col in (("jockey", "jockey"), ("trainer", "tname")):
        idc = f"{who}_id"
        ids = e.groupby(name_col)[idc].agg(lambda s: sorted(set(s.dropna())))
        mp = {}
        for name, lst in ids.items():
            num = [x for x in lst if not str(x).startswith("a")]
            if len(num) == 1 and len(lst) > 1:
                for x in lst:
                    if x != num[0]:
                        mp[(name, x)] = num[0]
                        logs.append({"種類": who, "名前": name, "元の番号": x, "そろえた番号": num[0],
                                     "件数": int(((e[name_col] == name) & (e[idc] == x)).sum())})
        key = list(zip(e[name_col], e[idc]))
        new_ids = [mp.get(k, k[1]) for k in key]
        ch = e[idc].to_numpy() != pd.Series(new_ids).to_numpy()
        con.executemany(f"UPDATE entries SET {idc}=? WHERE rowid=?",
                        [(v, int(r)) for v, r, c in zip(new_ids, e["rid_"], ch) if c])
        print(f"{who}: 番号をそろえた人 {len({k[0] for k in mp})} / 付け替えた行 {int(ch.sum())}")
    con.commit()
    pd.DataFrame(logs).to_csv(ROOT / "reports" / "id_merge.csv", index=False, encoding="utf-8-sig")
    print(f"レース: 今 {n_new} + 古い {n_all - n_new} = {n_all} → {ALL}")


if __name__ == "__main__":
    main()
