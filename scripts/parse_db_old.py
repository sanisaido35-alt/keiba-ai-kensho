"""db.netkeiba.com から保存した古いレース（scrape_db_old.py）を読み取って、history.db と同じ形の data/history_old.db に入れる。
2026-11-29。アラブ系のレースは入れない（ユーザー「アラブ馬とかは除外していい」）。

今の history.db（nar.netkeiba.com の結果ページ）と違う所:
  - race_data02 はページに無いので、同じ形の文字列を作る（"<回> <場> <日>日目 サラ系４歳以上 C2 9頭 本賞金:25.0万円"）。
    クラスは見出し（例 "C2三 4歳以上"）の最初の語から末尾の一二三四五…を外したもの。本賞金は1着の賞金だけ。
  - 調教師の所属は "[地]" としか出ないので、他地区の所属は分からない（build_clean では兵庫扱いになる）。
  - 騎手・調教師の番号が今のDBと違う人がいる（今のDBは a0274 のような番号）。DBをつなぐときに名前で付け替える（merge_old.py）。
  - 単勝オッズは2005年ごろまで "---"（空になる）。上がり3Fは2006年ごろまで無い。
使い方: .venv\\Scripts\\python.exe scripts\\parse_db_old.py [--year 2012]
"""
import argparse
import gzip
import re
import sqlite3
import sys
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrape_history import ENTRY_COLS, RACE_COLS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "dbold" / "race"
DB = ROOT / "data" / "history_old.db"
TRACK = {"50": "園田", "51": "姫路"}
Z = str.maketrans("0123456789", "０１２３４５６７８９")
GOING = {"良": "良", "稍重": "稍", "稍": "稍", "重": "重", "不良": "不", "不": "不"}


def txt(el):
    return el.get_text(" ", strip=True) if el else ""


def parse(rid: str, html: str):
    s = BeautifulSoup(html, "lxml")
    dl = s.select_one("dl.racedata")
    if dl is None:
        return None
    h1 = txt(dl.select_one("h1"))
    small = txt(s.select_one("p.smalltxt"))
    if "アラブ" in h1 or "アラブ" in small or "ア系" in h1:
        return "arab"
    span = txt(dl.select_one("span")).replace("\xa0", " ")
    m = re.search(r"(ダ|芝)\s*(右|左|直線)?\s*(\d+)m", span)
    weather = re.search(r"天候\s*:\s*(\S+)", span)
    going = re.search(r"(?:ダート|芝)\s*:\s*(\S+)", span)
    post = re.search(r"発走\s*:\s*(\d{1,2}:\d{2})", span)
    dm = re.search(r"(\d{4})年(\d{2})月(\d{2})日\s*(\d+)回\S*?(\d+)日目", small)
    date = f"{rid[:4]}-{rid[6:8]}-{rid[8:10]}"
    kai, day = (dm.group(4), dm.group(5)) if dm else ("", "")
    tab = s.select_one("table.race_table_01")
    if tab is None:
        return None
    heads = [re.sub(r"\s+", "", th.get_text("", strip=True)) for th in tab.select("tr")[0].select("th")]
    col = {h: i for i, h in enumerate(heads)}
    rows = []
    for tr in tab.select("tr")[1:]:
        td = tr.select("td")
        if len(td) < len(heads) - 2:
            continue
        g = lambda name: txt(td[col[name]]) if name in col and col[name] < len(td) else ""
        a_h = td[col["馬名"]].select_one("a[href*='/horse/']")
        a_j = td[col["騎手"]].select_one("a[href*='/jockey/']")
        a_t = td[col["調教師"]].select_one("a[href*='/trainer/']") if "調教師" in col else None
        hid = re.search(r"/horse/(\w+)", a_h["href"]).group(1) if a_h else ""
        jid = re.search(r"/jockey/(?:result/recent/)?(\w+)", a_j["href"]).group(1) if a_j else ""
        tid = re.search(r"/trainer/(?:result/recent/)?(\w+)", a_t["href"]).group(1) if a_t else ""
        trainer = re.sub(r"^\[\S+\]\s*", "", g("調教師"))
        bw = g("馬体重").replace("(", " (")
        rows.append({"race_id": rid, "finish": {"取": "取消", "除": "除外", "中": "中止"}.get(g("着順"), g("着順")), "waku": g("枠番"), "umaban": g("馬番"),
                     "horse_name": txt(a_h) or g("馬名"), "horse_id": hid, "sex_age": g("性齢"),
                     "weight_carried": g("斤量"), "jockey": txt(a_j) or g("騎手"), "jockey_id": jid,
                     "time": g("タイム"), "margin": g("着差"), "ninki": g("人気"),
                     "win_odds": "" if g("単勝") in ("---", "-") else g("単勝"),
                     "last3f": "" if g("上り") in ("---", "-") else g("上り"),
                     "trainer": trainer, "trainer_id": tid, "body_weight": bw, "passing": g("通過"), "extra": "",
                     "_prize": g("賞金(万円)")})
    if not rows:
        return None
    cls = re.sub(r"[一二三四五六七八九十]+$", "", h1.split()[0]) if h1 else ""
    age = h1.split()[1] if len(h1.split()) > 1 else ""
    p1 = next((r["_prize"] for r in rows if r["finish"] == "1"), "")
    d2 = f"{kai}回 {TRACK[rid[4:6]]} {day}日目 サラ系{age.translate(Z)} {cls} {len(rows)}頭 本賞金:{p1}万円"
    # コーナー通過順位
    corners = []
    ct = s.select_one("table[summary='コーナー通過順位']")
    if ct:
        for tr in ct.select("tr"):
            th, td = tr.select_one("th"), tr.select_one("td")
            if th and td:
                n = re.search(r"(\d)", txt(th))
                corners.append(f"{n.group(1) if n else ''} コーナー={txt(td).replace(' ', '')}")
    race = {"race_id": rid, "date": date, "track": TRACK[rid[4:6]], "race_no": int(rid[10:12]),
            "race_name": h1.split()[0] if h1 else "", "post_time": post.group(1) if post else "",
            "surface": m.group(1) if m else "", "distance": m.group(3) if m else "", "direction": (m.group(2) or "") if m else "",
            "weather": weather.group(1) if weather else "", "going": GOING.get(going.group(1), going.group(1)) if going else "",
            "race_data02": d2, "n_horses": str(len(rows)), "corners": " / ".join(corners), "laps_cum": "", "laps": ""}
    pays = []
    for pt in s.select("table.pay_table_01"):
        for tr in pt.select("tr"):
            th, tds = tr.select_one("th"), tr.select("td")
            if th and len(tds) >= 3:
                pays.append({"race_id": rid, "bet_type": txt(th),
                             "numbers": tds[0].get_text(" ", strip=True),
                             "payout": " ".join(x + "円" for x in tds[1].get_text(" ", strip=True).split()),
                             "ninki": " ".join(x + "人気" for x in tds[2].get_text(" ", strip=True).split())})
    for r in rows:
        r.pop("_prize")
    return race, rows, pays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", default="")
    a = ap.parse_args()
    con = sqlite3.connect(DB)
    con.executescript(f"""
        CREATE TABLE IF NOT EXISTS races ({", ".join(c + (" TEXT PRIMARY KEY" if c == "race_id" else "") for c in RACE_COLS)});
        CREATE TABLE IF NOT EXISTS entries ({", ".join(ENTRY_COLS)});
        CREATE INDEX IF NOT EXISTS ix_entries_race ON entries(race_id);
        CREATE TABLE IF NOT EXISTS payouts (race_id, bet_type, numbers, payout, ninki);
        CREATE TABLE IF NOT EXISTS skipped (race_id TEXT PRIMARY KEY, why TEXT);
    """)
    done = {r[0] for r in con.execute("SELECT race_id FROM races UNION SELECT race_id FROM skipped")}
    files = sorted((RAW / a.year).glob("*.html.gz") if a.year else RAW.glob("*/*.html.gz"))
    n_ok = n_arab = n_bad = 0
    for f in files:
        rid = f.name[:12]
        if rid in done:
            continue
        out = parse(rid, gzip.decompress(f.read_bytes()).decode("utf-8", errors="replace"))
        if out in (None, "arab"):
            con.execute("INSERT OR REPLACE INTO skipped VALUES (?,?)", (rid, out or "読めない"))
            n_arab += out == "arab"
            n_bad += out is None
            continue
        race, rows, pays = out
        con.execute(f"INSERT OR REPLACE INTO races VALUES ({','.join('?' * len(RACE_COLS))})", [race[c] for c in RACE_COLS])
        con.execute("DELETE FROM entries WHERE race_id=?", (rid,))
        con.executemany(f"INSERT INTO entries VALUES ({','.join('?' * len(ENTRY_COLS))})", [[r[c] for c in ENTRY_COLS] for r in rows])
        con.execute("DELETE FROM payouts WHERE race_id=?", (rid,))
        con.executemany("INSERT INTO payouts VALUES (?,?,?,?,?)", [[p[k] for k in ("race_id", "bet_type", "numbers", "payout", "ninki")] for p in pays])
        n_ok += 1
        if n_ok % 500 == 0:
            con.commit()
            print(f"  {n_ok}レース", flush=True)
    con.commit()
    print(f"入れた {n_ok} / アラブ系で飛ばした {n_arab} / 読めなかった {n_bad}")


if __name__ == "__main__":
    main()
