"""園田・姫路の古いレース（1998-01〜2016-11-21）を netkeiba のデータベース（db.netkeiba.com）から取って保存する。
2026-11-29 ユーザー依頼「29年分取れるなら取って」。

- 今のDB（nar.netkeiba.com から、2016-11-22〜）と同じ race_id・horse_id なので、馬の突き合わせは要らない。
- 中身（2026-11-29 に数レース見た）: 単勝オッズは2006年ごろから全馬分ある（2005年以前は人気だけ）。
  上がり3Fは2007年ごろから、コーナー通過順は2002〜2005年ごろから。
- keiba.go.jp は robots.txt でレース情報のページが禁止されているので使わない。
- この段階ではページを保存するだけ（解析は別）。新しい年から古い年へ順に取る（オッズのある年を先に）。
- 途中で止めても、もう一度起動すれば保存済みは飛ばして続きから。間隔は1ページ3秒。

保存先: data/raw/dbold/list/YYYY/YYYYMMDD.html.gz（日付ごとのレース一覧）
        data/raw/dbold/race/YYYY/<race_id>.html.gz（各レース）
ログ:   logs/scrape_db_old.log
使い方: .venv\\Scripts\\python.exe scripts\\scrape_db_old.py [--start 1998-01-01] [--end 2016-11-21]
"""
import argparse
import logging
import re
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nk import Fetcher  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "dbold"
LOG = ROOT / "logs" / "scrape_db_old.log"
TRACKS = ("50", "51")   # 園田, 姫路


def log(msg):
    print(msg, flush=True)
    logging.info(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="1998-01-01")
    ap.add_argument("--end", default="2016-11-21")
    a = ap.parse_args()
    LOG.parent.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOG, level=logging.INFO, format="%(asctime)s %(message)s", encoding="utf-8")
    f = Fetcher(wait_sec=3.0)
    s, e = date.fromisoformat(a.start), date.fromisoformat(a.end)
    days = [e - timedelta(days=i) for i in range((e - s).days + 1)]   # 新しい日から
    log(f"開始 {s}〜{e}（{len(days)}日）")
    n_race = n_new = 0
    for i, d in enumerate(days, 1):
        ymd = f"{d:%Y%m%d}"
        try:
            html = f.get(f"https://db.netkeiba.com/race/list/{ymd}/", cache=RAW / "list" / ymd[:4] / f"{ymd}.html.gz")
        except Exception as ex:   # 取れない日は飛ばす（次に起動したときにまた試す）
            log(f"  一覧の取得に失敗 {d}: {ex}")
            continue
        ids = sorted({r for r in re.findall(r"/race/(\d{12})", html) if r[4:6] in TRACKS})
        for rid in ids:
            c = RAW / "race" / rid[:4] / f"{rid}.html.gz"
            if c.exists():
                continue
            try:
                f.get(f"https://db.netkeiba.com/race/{rid}/", cache=c)
                n_new += 1
            except Exception as ex:
                log(f"  レースの取得に失敗 {rid}: {ex}")
        n_race += len(ids)
        if i % 30 == 0 or i == len(days):
            log(f"{d} まで {i}/{len(days)}日 / 園田・姫路 {n_race}レース（今回新しく取った {n_new}）")
    log("完了")


if __name__ == "__main__":
    main()
