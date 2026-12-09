#!/bin/bash
# 全場を混ぜた学習の1体目の比較（2026-12-10、Muse 058 §4.2・069 §7）。重い計算は1つずつ、順番に。
#   ① 比べる相手: m008_10y_s1（種1、1体）を地区ごとに学習（run_full.py、データの最後の日まで）
#   ② 混ぜた学習: 同じ m008_10y_s1 の設定で、8地区を混ぜて学習（run_mixed.py）
# 学習は毎月その月より前だけ。オッズ・人気は勝率に使わない。
cd /c/Users/TAKUJI/Documents/keiba_ai_other
PY=../keiba_ai/.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01
L=logs/run_mixed_all.log
for r in 兵庫 高知 佐賀 東海 金沢 北海道 岩手 南関東; do
  export KEIBA_REGION=$r
  mkdir -p experiments/$r/models experiments/$r/preds
  cp ../keiba_ai/experiments/models/m008_10y_s1.json experiments/$r/models/m008_10y_s1.json
  echo "$(date '+%m-%d %H:%M') $r s1 開始" >> $L
  $PY -W ignore -u scripts/run_full.py m008_10y_s1 > logs/s1_full_$r.log 2>&1
  echo "$(date '+%m-%d %H:%M') $r s1 終了 $(tail -1 logs/s1_full_$r.log)" >> $L
done
unset KEIBA_REGION
echo "$(date '+%m-%d %H:%M') 混ぜた学習 開始" >> $L
$PY -W ignore -u scripts/run_mixed.py m008_10y_s1 兵庫 高知 佐賀 東海 金沢 北海道 岩手 南関東 > logs/mixed_s1.log 2>&1
echo "$(date '+%m-%d %H:%M') 混ぜた学習 終了 $(tail -1 logs/mixed_s1.log)" >> $L
echo "$(date '+%m-%d %H:%M') 全部終了" >> $L
