#!/bin/bash
# 全14場の集計（2026-12-09）: m012 を地区ごとに、データの最後の日まで月ごとに回す。重い計算は1つずつ、順番に。
#   ① すでに特徴量がある3地区（高知・佐賀・東海）を回す
#   ② history.db（12場のページを整形前の形で持っている）から data/keiba_14.db を作る（今の keiba.db は触らない）
#   ③ 残り4地区（金沢・北海道・岩手・南関東）の特徴量を作って回す
# 学習は毎月その月より前だけ。オッズ・人気は勝率に使わない（arena.py のまま）。
cd /c/Users/TAKUJI/Documents/keiba_ai_other
PY=../keiba_ai/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01
run() {
  export KEIBA_REGION=$1
  mkdir -p experiments/$1/models experiments/$1/preds
  cp ../keiba_ai/experiments/models/m012.json experiments/$1/models/m012.json
  echo "$(date '+%m-%d %H:%M') $1 m012 開始" >> logs/run_14tracks.log
  $PY -W ignore -u scripts/run_full.py m012 > logs/m012_full_$1.log 2>&1
  echo "$(date '+%m-%d %H:%M') $1 m012 終了 $(tail -1 logs/m012_full_$1.log)" >> logs/run_14tracks.log
}
for r in 高知 佐賀 東海; do run $r; done
echo "$(date '+%m-%d %H:%M') build_clean 開始" >> logs/run_14tracks.log
$PY -W ignore scripts/build_clean.py --src data/history.db --dst data/keiba_14.db > logs/build_clean_14.log 2>&1
echo "$(date '+%m-%d %H:%M') build_clean 終了 $(tail -1 logs/build_clean_14.log)" >> logs/run_14tracks.log
export KEIBA_DB=data/keiba_14.db
for r in 金沢 北海道 岩手 南関東; do
  export KEIBA_REGION=$r
  echo "$(date '+%m-%d %H:%M') $r 特徴量 開始" >> logs/run_14tracks.log
  $PY -W ignore scripts/make_dataset.py > logs/make_dataset_$r.log 2>&1
  echo "$(date '+%m-%d %H:%M') $r 特徴量 終了 $(tail -1 logs/make_dataset_$r.log)" >> logs/run_14tracks.log
  [ -f data/$r/dataset.pkl ] && run $r
done
echo "$(date '+%m-%d %H:%M') 全部終了" >> logs/run_14tracks.log
