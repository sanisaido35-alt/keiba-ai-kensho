"""検証の期間設定。ここを変えるときは実験台帳にも理由を残すこと。

TRAIN_START  : 学習に使う最初の日。DBの最初の1年は過去走が短いので使わない
VALID_START  : ウォークフォワード検証で予測する最初の月
HOLDOUT_START: これ以降は封印期間。改善の試行錯誤には絶対に使わず、最終確認で1回だけ使う
10年分の検証では環境変数 KEIBA_TRAIN_START / KEIBA_VALID_START で開始日だけを前に動かす。
"""
import os

TRAIN_START = os.environ.get("KEIBA_TRAIN_START", "2022-11-20")
VALID_START = os.environ.get("KEIBA_VALID_START", "2024-01-01")
HOLDOUT_START = "2025-11-20"     # 封印期間の始まりは環境変数でも動かせない
