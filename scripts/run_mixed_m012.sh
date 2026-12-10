#!/bin/bash
# 混ぜた学習の2段目（2026-12-10、Muse 058 §4.2）: 1体で確認の期間のAI−市場が地区ごと以上（+0.0027）だったので、m012（5体の合議）の設定で8地区を混ぜて学習する。
cd /c/Users/TAKUJI/Documents/keiba_ai_other
export PYTHONIOENCODING=utf-8 KEIBA_TRAIN_START=2017-11-20 KEIBA_VALID_START=2019-01-01
echo "$(date '+%m-%d %H:%M') 混ぜた学習 m012 開始" >> logs/run_mixed_all.log
../keiba_ai/.venv/Scripts/python.exe -W ignore -u scripts/run_mixed.py m012 兵庫 高知 佐賀 東海 金沢 北海道 岩手 南関東 > logs/mixed_m012.log 2>&1
echo "$(date '+%m-%d %H:%M') 混ぜた学習 m012 終了 $(tail -1 logs/mixed_m012.log)" >> logs/run_mixed_all.log
