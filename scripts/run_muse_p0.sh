#!/bin/bash
# Museの提案P0: 元の89個＋1グループずつ、lin04allと同じ条件（区切りを毎年作り直す）で回す。1つずつ順番に。
cd /c/Users/TAKUJI/Documents/keiba_ai_other
PY=/c/Users/TAKUJI/Documents/keiba_ai/.venv/Scripts/python.exe
for g in g1_枠と頭数 g2_距離 g3_先行馬の数 g4_上がりと距離; do
  n=lin04x_${g%%_*}
  echo "$(date '+%F %T') $n 開始" >> logs/muse_p0.log
  KEIBA_REGION=兵庫全 KEIBA_TRAIN_START=1998-01-01 LIN_START=2006-01-01 LIN_DATASET=dataset_x.pkl LIN_FEATS=reports/兵庫全/feats_$g.json PYTHONIOENCODING=utf-8 \
    $PY -W ignore -u scripts/lin_bins.py --name $n --l2 0.001 --rebin > logs/$n.log 2>&1 || echo "$n 失敗" >> logs/muse_p0.log
  echo "$(date '+%F %T') $n 終了" >> logs/muse_p0.log
done
