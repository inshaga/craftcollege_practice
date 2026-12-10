# -*- coding: utf-8 -*-
"""2-3 操作できるデータアプリ（配布スケルトン）。

このファイルに、受講データのダッシュボードを自分で作っていく。
課題（配布の「課題.pdf」）の Q1 から順に埋める。
使うデータは Craft College を題材にした学習用の想定データ（架空。実在の受講実績ではない）。

データの置き場所:
    このデータは 2-1「Pythonによるデータ分析」とまったく同じもの。同じデータを何度も配らないよう、
    2-1 の単元フォルダにだけ置いてある。2-1 の dataset フォルダを、この単元のフォルダにコピーしてから始めること
    （中身は データ一式.zip と データ定義書.pdf）。zip は下の ensure_dataset() が初回に自動で解凍する。

起動:
    cd 2-3_data_app && streamlit run app/app.py

設計の型：
    「分析ロジック（pandas の関数）」と「画面（Streamlit）」を混ぜない。
    分析は下の純粋関数に書く。画面は main() に書き、関数を呼ぶだけにする。
"""

import math
import random
import zipfile
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

DATA_DIR = "dataset"  # 2-1 からコピーしてきた dataset フォルダ
PASS = ["優秀合格", "合格"]


def ensure_dataset(data_dir: str = DATA_DIR) -> None:
    """dataset/データ一式.zip を、最初の1回だけ自動で解凍する（2-1 のノートブックと同じ方式）。"""
    base = Path(data_dir)
    zip_path = base / "データ一式.zip"
    if not zip_path.exists():
        return
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if not (base / name).exists():
                z.extract(name, base)


# ---- 分析ロジック（Streamlit に依存しない純粋な関数・Q1 で作る） ----------


def _csv_dir(data_dir: str) -> Path:
    """CSV が直下にあればそこ、なければ「データ一式」フォルダの中を使う。"""
    base = Path(data_dir)
    if (base / "受講生.csv").exists():
        return base
    return base / "データ一式"


def read_table(file_name: str, data_dir: str = DATA_DIR) -> pd.DataFrame:
    """データフォルダから、指定した名前の CSV を1つ読んで返す（Q8: ファイル名を外から渡せる）。"""
    ensure_dataset(data_dir)
    return pd.read_csv(_csv_dir(data_dir) / file_name)


def load_data(data_dir: str = DATA_DIR) -> pd.DataFrame:
    """受講生・課題成績・学習ログを 受講生ID で結合し、受講生1人1行の表にして返す。

    追加する列:
        合格フラグ   : 最終結果が「優秀合格」「合格」なら True
        平均点       : 課題の点数の平均（提出なしは欠損）
        課題提出数   : 提出した課題の件数（提出なしは 0）
        総クリック数 : 学習ログのクリック数の合計（ログはデータサイエンス基礎のみ。
                       ほかの講座は欠損のまま。同講座でログのない人は 0）
    """
    students = read_table("受講生.csv", data_dir)
    grades = read_table("課題成績.csv", data_dir)
    logs = read_table("学習ログ.csv", data_dir)

    # 課題成績を受講生ごとに集計（点数が空欄の提出も「提出」として数える）
    grade_agg = grades.groupby("受講生ID").agg(
        平均点=("点数", "mean"),
        課題提出数=("課題ID", "count"),
    )
    # 学習ログを受講生ごとに集計
    click_agg = logs.groupby("受講生ID")["クリック数"].sum().rename("総クリック数")

    # 受講生を左にして結合（受講生は全員残す）
    df = students.merge(
        grade_agg, on="受講生ID", how="left", validate="one_to_one"
    ).merge(click_agg, on="受講生ID", how="left", validate="one_to_one")

    df["合格フラグ"] = df["最終結果"].isin(PASS)
    df["課題提出数"] = df["課題提出数"].fillna(0).astype(int)
    # ログを取っている講座で記録がない人はクリック 0（ほかの講座は欠損のまま）
    logged = df["講座名"] == "データサイエンス基礎"
    df.loc[logged, "総クリック数"] = df.loc[logged, "総クリック数"].fillna(0)
    df["総クリック数"] = df["総クリック数"].astype("Int64")
    return df


ALL = "すべて"  # セレクトボックスの「絞り込まない」選択肢


def _match(series: pd.Series, choice) -> pd.Series:
    """1つの列について、選択に合う行を True にした条件を返す。

    choice が 'すべて'・None・空リストなら絞らない（全行 True）。
    文字列ならその値と一致する行、リストならそのどれかと一致する行。
    """
    if choice is None or choice == ALL:
        return pd.Series(True, index=series.index)
    if isinstance(choice, str):
        return series == choice
    choices = list(choice)
    if not choices or ALL in choices:
        return pd.Series(True, index=series.index)
    return series.isin(choices)


def filter_rows(df, selections: dict):
    """selections = {列名: 選んだ値} の条件で、表を絞り込んで返す。

    Q8: 以前の filter_students は "講座名"・"年代"・"学歴" を関数の中で決め打ちしていたため、
    その列がない表（売上データなど）を渡すと KeyError で壊れた。
    列名は呼ぶ側が渡すように直したので、どの表にも同じ関数が使える。

    選んだ値は 'すべて'（selectbox）か、値のリスト（multiselect）。
    'すべて'・空リストの項目は絞り込まない。条件はすべて AND でつなぐ。
    """
    mask = pd.Series(True, index=df.index)
    for col, choice in selections.items():
        mask &= _match(df[col], choice)
    return df[mask].reset_index(drop=True)


def kpis(df) -> dict:
    """絞り込んだ受講生の主要指標を dict で返す。

    受講生数   : 行数（int）
    合格率     : 合格フラグが True の割合（%）
    平均点     : 平均点の列の平均（提出がなく欠損の人は除く）
    平均クリック: 総クリック数の平均（学習ログのない＝欠損の人は除く）

    0除算を避けるため、計算に使える人が0人の指標は None を返す（画面側で「-」と表示する）。
    """
    n = len(df)
    scores = df["平均点"].dropna()
    clicks = df["総クリック数"].dropna()
    return {
        "受講生数": n,
        "合格率": float(df["合格フラグ"].sum() / n * 100) if n > 0 else None,
        "平均点": float(scores.mean()) if len(scores) > 0 else None,
        "平均クリック": float(clicks.mean()) if len(clicks) > 0 else None,
    }


def pass_rate_by(df, col) -> pd.DataFrame:
    """col（講座名・学歴・年代 など）ごとの合格率（%）を返す。

    返す表の列: col, 受講生数, 合格者数, 合格率
    グループごとに人数は1人以上なので、0除算は起きない。
    df が0行のときは、同じ列を持つ空の表を返す。
    """
    out = (
        df.groupby(col)["合格フラグ"]
        .agg(受講生数="count", 合格者数="sum")
        .reset_index()
    )
    out["合格者数"] = out["合格者数"].astype(int)
    out["合格率"] = (out["合格者数"] / out["受講生数"] * 100).round(1)
    return out


RESULT_ORDER = ["優秀合格", "合格", "不合格", "途中退会"]  # 最終結果の表示順


def result_breakdown(df) -> pd.DataFrame:
    """最終結果（優秀合格・合格・不合格・途中退会）ごとの人数を返す。

    返す表の列: 最終結果, 人数
    絞り込みで0人になった結果も 0 として必ず4行返す（並び順は RESULT_ORDER）。
    """
    counts = df["最終結果"].value_counts().reindex(RESULT_ORDER, fill_value=0)
    return counts.rename_axis("最終結果").reset_index(name="人数")


def clicks_by_pass(df) -> pd.DataFrame:
    """学習量と合否：合格・非合格それぞれの平均総クリック数を返す。

    対象は学習ログのある（総クリック数が欠損でない）受講生だけ。
    返す表の列: 合否, 人数, 平均総クリック数
    対象者が1人もいないときは空の表を返す（画面側で「いません」と表示する）。
    """
    logged = df.dropna(subset=["総クリック数"])
    if logged.empty:
        return pd.DataFrame(columns=["合否", "人数", "平均総クリック数"])
    out = (
        logged.assign(合否=logged["合格フラグ"].map({True: "合格", False: "非合格"}))
        .groupby("合否")["総クリック数"]
        .agg(人数="count", 平均総クリック数="mean")
        .reindex(["合格", "非合格"])
        .dropna()  # 合格だけ・非合格だけの絞り込みでは片方の行がない
        .reset_index()
    )
    out["人数"] = out["人数"].astype(int)
    out["平均総クリック数"] = out["平均総クリック数"].astype(float).round(1)
    return out


def to_csv_bytes(df) -> bytes:
    """表を CSV のバイト列にする。

    utf-8-sig（先頭に BOM という目印を付けた UTF-8）にするので、
    Excel で開いても日本語が文字化けしない。行番号（index）は書き出さない。
    """
    return df.to_csv(index=False).encode("utf-8-sig")


# ---- Q8: データごとに違う部分は、ここにまとめる（列名を決め打ちしない） ----------
# filters: サイドバーで絞り込む列（列名, 表示名, 選び方）。single は1つだけ選ぶ、multi は複数選べる。
#          選択肢をクリックで選び、もう一度クリックで外す。何も選ばなければ「すべて」。
DATASETS = {
    "受講生": {
        "title": "受講データ ダッシュボード",
        "load": load_data,
        "unit": "人",
        "filters": [
            ("講座名", "講座", "single"),
            ("年代", "年代", "multi"),
            ("学歴", "学歴", "multi"),
        ],
    },
    "売上": {
        "title": "売上データ ダッシュボード",
        "load": lambda: read_table("売上データ.csv"),
        "unit": "件",
        "filters": [
            ("商品名", "商品名", "single"),
            ("担当者", "担当者", "multi"),
            ("支払方法", "支払方法", "multi"),
        ],
    },
}
DATASET = "受講生"  # ここを "売上" に変えると、アプリ全体が売上データで動く

# 合格率・平均点・学習量の表示（Q3〜Q5）に必要な列。受講生データにしかない。
STUDENT_COLUMNS = {
    "合格フラグ",
    "平均点",
    "総クリック数",
    "最終結果",
    "講座名",
    "学歴",
    "年代",
}


@st.cache_data
def get_data(name: str):
    # name を引数にすることで、データを替えたときにキャッシュも別々に持つ
    return DATASETS[name]["load"]()


# ---- デザイン（HTML / CSS）----------------------------------------------
# 見た目の部品は「HTML の文字列を返す関数」にまとめ、画面側で st.html() に渡す。
# st.html では JavaScript が動かないため、動き（アニメーション）はすべて CSS で付けている。
# データ由来の文字は escape() してから HTML に入れる（表示が崩れたり、タグとして解釈されたりしないように）。

RESULT_COLORS = {  # 合格系は明るいグレージュ、強調したい「途中退会」だけ赤
    "優秀合格": "#d6ccc2",
    "合格": "#a3968a",
    "不合格": "#6b6058",
    "途中退会": "#c0392b",
}

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Noto+Sans+JP:wght@400;500;700;900&display=swap');

/* CSS だけで数値を動かすための「型付きの変数」
   注意: st.html は安全のため「小なり記号の直後に文字」がある style を丸ごと削除する。
   そのため integer などの型名の前の「小なり記号」を、CSS のエスケープ \\3c で書いている（意味は同じ）。 */
@property --n      { syntax: '\\3c integer>'; inherits: false; initial-value: 0; }
@property --p      { syntax: '\\3c number>';  inherits: false; initial-value: 0; }
@property --reveal { syntax: '\\3c angle>';   inherits: false; initial-value: 0deg; }

/* 配色：濃い茶色とグレーを基本に、強調したいところだけ赤（--red）を使う */
:root {
  --bg: #171310;
  --panel-2: rgba(255, 244, 232, .05);  /* タイルの中の一段明るい面（トラックなど） */
  --line: rgba(255, 240, 225, .08);     /* 枠線 */
  --text: #ece5de;
  --muted: #9a8f85;
  --faint: rgba(236, 229, 222, .38);    /* 平均値など、うっすら見せる文字 */
  --grey-1: #c9beb3;
  --grey-2: #9c8f84;
  --grey-3: #6b6058;
  --red: #c0392b;
  --red-2: #d9574a;
  --ease: cubic-bezier(.16, 1, .3, 1);

  /* クリアタイル：上がほんのり明るい半透明の面 ＋ 上辺の光 ＋ 下に落ちるやわらかい影 */
  --tile-bg:
    linear-gradient(165deg, rgba(255, 246, 236, .065) 0%, rgba(255, 246, 236, .025) 40%, rgba(0, 0, 0, .06) 100%),
    rgba(36, 30, 26, .55);
  --tile-shadow:
    inset 0 1px 0 rgba(255, 246, 236, .08),
    inset 0 -1px 0 rgba(0, 0, 0, .25),
    0 1px 2px rgba(0, 0, 0, .3),
    0 18px 40px -18px rgba(0, 0, 0, .75);
  --tile-shadow-hover:
    inset 0 1px 0 rgba(255, 246, 236, .1),
    inset 0 -1px 0 rgba(0, 0, 0, .25),
    0 2px 4px rgba(0, 0, 0, .3),
    0 26px 50px -20px rgba(0, 0, 0, .85);
}

/* ---------- ページ全体（タイルが浮いて見えるよう、背景にごく薄い明暗を付ける） ---------- */
.stApp { font-family: "Inter", "Noto Sans JP", sans-serif; }
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1100px 620px at 12% -12%, rgba(150, 110, 80, .14), transparent 62%),
    radial-gradient(900px 560px at 100% 0%, rgba(192, 57, 43, .06), transparent 60%),
    radial-gradient(1000px 700px at 50% 120%, rgba(120, 95, 75, .10), transparent 60%),
    var(--bg);
  background-attachment: fixed;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.2rem; max-width: 1360px; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(34, 28, 24, .92), rgba(24, 20, 17, .92));
  border-right: 1px solid var(--line);
  box-shadow: 8px 0 30px -18px rgba(0, 0, 0, .8);
}

/* ---------- クリアタイル（パネル・カード共通） ---------- */
[class*="st-key-panel-"], .ux-card, .ux-side-count {
  background: var(--tile-bg);
  border: 1px solid var(--line);
  box-shadow: var(--tile-shadow);
  backdrop-filter: blur(14px) saturate(1.1);
  -webkit-backdrop-filter: blur(14px) saturate(1.1);
}
[class*="st-key-panel-"] {
  border-radius: 16px;
  padding: 22px 24px 18px;
  animation: ux-rise .9s var(--ease) both;
}
@keyframes ux-rise { from { opacity: 0; transform: translateY(14px); filter: blur(4px); } }

/* ---------- 見出し ---------- */
.ux-hero { padding: 6px 2px 26px; animation: ux-rise 1s var(--ease) both; }
.ux-title {
  margin: 4px 0 8px; font: 900 clamp(28px, 3.6vw, 42px)/1.15 "Noto Sans JP", sans-serif; letter-spacing: .01em;
  background: linear-gradient(180deg, #f6f0ea 0%, #cdbfb2 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.ux-sub { margin: 0 0 16px; color: var(--muted); font-size: 14.5px; }
.ux-chips { display: flex; flex-wrap: wrap; gap: 8px; }
.ux-chip {
  font-size: 12.5px; color: var(--text); padding: 6px 12px; border-radius: 999px;
  background: var(--tile-bg); border: 1px solid var(--line); box-shadow: inset 0 1px 0 rgba(255, 246, 236, .07);
  animation: ux-rise .7s var(--ease) both; animation-delay: var(--d, 0s);
}
.ux-chip b { color: var(--muted); font-weight: 600; margin-right: 6px; }

/* ---------- KPI カード ---------- */
.ux-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 16px; margin-bottom: 8px; }
.ux-card {
  position: relative; overflow: hidden; padding: 20px 22px; border-radius: 16px;
  animation: ux-rise .9s var(--ease) both; animation-delay: var(--d, 0s);
  transition: transform .4s var(--ease), box-shadow .4s var(--ease);
}
.ux-card::before {  /* 上辺に、アクセント色がにじむ細い光 */
  content: ""; position: absolute; left: 18px; right: 18px; top: 0; height: 1px;
  background: linear-gradient(90deg, transparent, var(--accent, var(--grey-2)), transparent); opacity: .8;
}
.ux-card:hover { transform: translateY(-3px); box-shadow: var(--tile-shadow-hover); }
.ux-kpi-label { font-size: 13px; color: var(--muted); letter-spacing: .04em; }
.ux-kpi-value { margin-top: 8px; font: 800 36px/1.05 "Inter", sans-serif; color: var(--text); font-variant-numeric: tabular-nums; }
.ux-kpi-value small { font-size: 15px; font-weight: 600; color: var(--muted); margin-left: 4px; }
.ux-card.is-key .ux-kpi-value { color: var(--red-2); }
.ux-kpi-foot { margin-top: 12px; font-size: 12px; color: var(--muted); }
.ux-count { animation: ux-count 1.6s var(--ease) both; animation-delay: var(--d, 0s); counter-reset: n var(--n); }
.ux-count::before { content: counter(n); }
@keyframes ux-count { from { --n: 0; } to { --n: var(--to); } }
.ux-mini { height: 5px; border-radius: 999px; background: var(--panel-2); overflow: hidden; margin-top: 10px; box-shadow: inset 0 1px 2px rgba(0, 0, 0, .35); }
.ux-mini i { display: block; height: 100%; width: var(--w); border-radius: inherit;
  background: linear-gradient(90deg, var(--grey-3), var(--grey-1));
  transform-origin: left; animation: ux-grow 1.4s var(--ease) both; animation-delay: calc(var(--d, 0s) + .2s); }
.ux-ring {
  position: absolute; right: 20px; top: 22px; width: 60px; height: 60px; border-radius: 50%;
  background: conic-gradient(from 0deg, #8f2a20, var(--red-2) calc(var(--p) * 1%), rgba(255, 244, 232, .06) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent 70%, #000 72%);
          mask: radial-gradient(farthest-side, transparent 70%, #000 72%);
  animation: ux-fill 1.8s var(--ease) both; animation-delay: var(--d, 0s);
}
@keyframes ux-fill { from { --p: 0; } to { --p: var(--to-p); } }

/* ---------- セクション見出し ---------- */
.ux-head { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 12px; margin-bottom: 4px; }
.ux-head h3 { margin: 0; white-space: nowrap; font: 700 17px/1.3 "Noto Sans JP", sans-serif; color: var(--text); }
.ux-head span { font-size: 12.5px; color: var(--muted); }

/* ---------- 横棒グラフ（合格率） ---------- */
.ux-bars { display: flex; flex-direction: column; gap: 12px; padding: 4px 0 4px; container-type: inline-size; }
.ux-row, .ux-avg-row { display: grid; grid-template-columns: minmax(110px, 180px) 1fr 74px; align-items: center; gap: 14px; }
.ux-row { animation: ux-rise .8s var(--ease) both; animation-delay: var(--d); }
.ux-avg-row { height: 16px; margin-bottom: -6px; }
.ux-avg-label {  /* 平均値の見出し（うっすら） */
  position: relative; height: 100%;
}
.ux-avg-label span {
  position: absolute; left: var(--avg); transform: translateX(-50%); white-space: nowrap;
  font-size: 11px; color: var(--faint); animation: ux-fade 1s ease both; animation-delay: 1s;
}
.ux-label { font-size: 13.5px; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ux-label em { font-style: normal; font-size: 10.5px; color: var(--muted); border: 1px solid var(--line); border-radius: 6px; padding: 1px 5px; margin-left: 6px; }
.ux-track { position: relative; height: 12px; border-radius: 999px; background: var(--panel-2); box-shadow: inset 0 1px 2px rgba(0, 0, 0, .35); }
.ux-fill {
  height: 100%; width: var(--w); border-radius: inherit;
  background: linear-gradient(90deg, #6f645c, #b9ada2);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .18), 0 2px 6px rgba(0, 0, 0, .3);
  transform-origin: left; animation: ux-grow 1.3s var(--ease) both; animation-delay: var(--d);
}
@keyframes ux-grow { from { transform: scaleX(0); } }
.ux-avg { position: absolute; top: -6px; bottom: -6px; left: var(--avg); width: 0;
  border-left: 1px dashed rgba(217, 87, 74, .55); animation: ux-fade 1s ease both; animation-delay: .9s; }
@keyframes ux-fade { from { opacity: 0; } }
.ux-val { text-align: right; font: 700 15px/1 "Inter", sans-serif; color: var(--text); font-variant-numeric: tabular-nums; }
.ux-val small { color: var(--muted); font-weight: 500; margin-left: 2px; }
.ux-row[data-tip] { position: relative; }
.ux-row[data-tip]:hover .ux-fill { filter: brightness(1.15); }
.ux-row[data-tip]:hover::after {
  content: attr(data-tip); position: absolute; left: 190px; top: -30px; z-index: 5;
  padding: 5px 10px; border-radius: 8px; font-size: 12px; color: var(--text); white-space: nowrap;
  background: rgba(20, 16, 13, .95); border: 1px solid var(--line); box-shadow: 0 8px 20px rgba(0, 0, 0, .4);
}
/* 幅が狭いとき（スマホなど）：ラベルを棒の上の行に移し、棒を横幅いっぱいに使う */
@container (max-width: 520px) {
  .ux-row, .ux-avg-row { grid-template-columns: 1fr 52px; column-gap: 10px; row-gap: 6px; }
  .ux-row .ux-label { grid-column: 1 / -1; }
  .ux-avg-row > div:first-child { display: none; }
  .ux-row[data-tip]:hover::after { left: 0; }
  .ux-val { font-size: 14px; }
}
.ux-legend-avg { margin-top: 12px; font-size: 12px; color: var(--muted); }
.ux-legend-avg i { display: inline-block; width: 0; height: 11px; border-left: 1px dashed rgba(217, 87, 74, .7); margin-right: 7px; vertical-align: -1px; }

/* ---------- ドーナツ（最終結果の内訳） ---------- */
.ux-donut-wrap { display: flex; align-items: center; gap: 24px; flex-wrap: wrap; padding: 10px 0 4px; }
.ux-donut { position: relative; width: 170px; height: 170px; flex: none; }
.ux-donut-ring {
  position: absolute; inset: 0; border-radius: 50%; background: var(--g);
  -webkit-mask: radial-gradient(farthest-side, transparent 64%, #000 65%), conic-gradient(#000 var(--reveal), transparent 0);
  -webkit-mask-composite: source-in;
          mask: radial-gradient(farthest-side, transparent 64%, #000 65%), conic-gradient(#000 var(--reveal), transparent 0);
          mask-composite: intersect;
  filter: drop-shadow(0 8px 14px rgba(0, 0, 0, .45));
  animation: ux-reveal 1.6s cubic-bezier(.65, 0, .35, 1) both;
}
.ux-donut::after {  /* 輪の上側に、ごく薄いつや */
  content: ""; position: absolute; inset: 0; border-radius: 50%; pointer-events: none;
  background: radial-gradient(circle at 35% 25%, rgba(255, 255, 255, .10), transparent 45%);
  -webkit-mask: radial-gradient(farthest-side, transparent 64%, #000 65%);
          mask: radial-gradient(farthest-side, transparent 64%, #000 65%);
}
@keyframes ux-reveal { from { --reveal: 0deg; } to { --reveal: 360deg; } }
.ux-donut-hole { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; }
.ux-donut-hole b { font: 800 28px/1 "Inter", sans-serif; color: var(--text); }
.ux-donut-hole span { margin-top: 6px; font-size: 12px; color: var(--muted); }
.ux-legend { list-style: none; margin: 0; padding: 0; display: grid; gap: 10px; min-width: 170px; flex: 1; }
.ux-legend li { display: grid; grid-template-columns: 14px 1fr auto 58px; align-items: center; gap: 10px; font-size: 13.5px; color: var(--text);
  animation: ux-rise .7s var(--ease) both; animation-delay: var(--d); }
.ux-legend li i { width: 10px; height: 10px; border-radius: 3px; background: var(--c); box-shadow: inset 0 1px 0 rgba(255, 255, 255, .25); }
.ux-legend li b { font: 700 14px/1 "Inter", sans-serif; color: var(--text); font-variant-numeric: tabular-nums; }
.ux-legend li em { font-style: normal; text-align: right; color: var(--muted); font-size: 12px; }

/* ---------- 縦棒（学習量と合否） ---------- */
.ux-cplot {
  position: relative; height: 200px; margin-top: 8px;
  display: flex; align-items: flex-end; justify-content: center; gap: 48px;
  border-bottom: 1px solid var(--line);
}
.ux-col { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; gap: 10px; height: 100%; width: 96px; }
.ux-col-val { font: 800 22px/1 "Inter", sans-serif; color: var(--text); animation: ux-rise .8s var(--ease) both; animation-delay: calc(var(--d) + .5s); }
.ux-col-val small { font-size: 12px; color: var(--muted); margin-left: 2px; font-weight: 500; }
.ux-col-bar {
  width: 58px; height: var(--h); min-height: 4px; border-radius: 10px 10px 2px 2px;
  background: linear-gradient(180deg, var(--c2), var(--c));
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .22), 0 10px 22px -8px rgba(0, 0, 0, .6);
  transform-origin: bottom; animation: ux-rise-bar 1.5s var(--ease) both; animation-delay: var(--d);
}
@keyframes ux-rise-bar { from { transform: scaleY(0); } }
.ux-cavg {  /* 平均値の横線（うっすら） */
  position: absolute; left: 0; right: 0; bottom: var(--avgh); height: 0;
  border-top: 1px dashed rgba(236, 229, 222, .22); animation: ux-fade 1s ease both; animation-delay: 1s;
}
.ux-cavg span { position: absolute; right: 0; bottom: 4px; font-size: 11px; color: var(--faint); }
.ux-clabels { display: flex; justify-content: center; gap: 48px; margin-top: 10px; }
.ux-clabels div { width: 96px; font-size: 13.5px; color: var(--text); text-align: center; }
.ux-clabels small { display: block; color: var(--muted); font-size: 11.5px; margin-top: 2px; }
.ux-insight {
  margin-top: 16px; padding: 12px 14px; border-radius: 12px; font-size: 13.5px; color: var(--text);
  background: linear-gradient(90deg, rgba(192, 57, 43, .10), rgba(255, 244, 232, .03));
  border: 1px solid var(--line); border-left: 2px solid var(--red);
  box-shadow: inset 0 1px 0 rgba(255, 246, 236, .05);
  animation: ux-rise .9s var(--ease) both; animation-delay: 1.1s;
}
.ux-insight b { color: var(--red-2); font-size: 16px; }

/* ---------- 空のとき・注意書き ---------- */
.ux-empty { padding: 28px; text-align: center; color: var(--muted); border: 1px dashed var(--line); border-radius: 12px; font-size: 14px; }
.ux-note { font-size: 12px; color: var(--muted); margin-top: 10px; }

/* ---------- サイドバー ---------- */
.ux-side-title { font: 800 12px/1 "Inter", sans-serif; letter-spacing: .16em; color: var(--muted); margin: 4px 0 14px; }
.ux-side-count { margin-top: 18px; padding: 16px; border-radius: 14px; }
.ux-side-count b { font: 800 26px/1 "Inter", sans-serif; color: var(--text); }
.ux-side-count span { color: var(--muted); font-size: 12.5px; margin-left: 4px; }

/* ---------- Streamlit の部品（タブ・ボタン）を整える ---------- */
.ux-side-hint { margin-top: 6px; font-size: 11.5px; line-height: 1.6; color: var(--faint); }
[data-testid="stSidebar"] [data-testid="stButtonGroup"] { gap: 6px; }
[data-testid="stBaseButton-pills"], [data-testid="stBaseButton-pillsActive"] {
  min-height: 30px; padding: 4px 12px; border-radius: 999px; font-size: 13px;
  border: 1px solid var(--line); color: var(--text);
  background: linear-gradient(180deg, rgba(255, 246, 236, .06), rgba(255, 246, 236, .02));
  box-shadow: inset 0 1px 0 rgba(255, 246, 236, .07), 0 2px 6px -2px rgba(0, 0, 0, .5);
  transition: transform .2s var(--ease), background .2s, border-color .2s, box-shadow .2s;
}
[data-testid="stBaseButton-pills"]:hover { transform: translateY(-1px); border-color: rgba(255, 240, 225, .2); color: var(--text); }
[data-testid="stBaseButton-pillsActive"] {  /* 選択中：赤 */
  color: #fff; border-color: rgba(217, 87, 74, .7);
  background: linear-gradient(180deg, var(--red-2), #a5301f);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .2), 0 6px 14px -6px rgba(192, 57, 43, .8);
}
[data-testid="stBaseButton-pillsActive"]:hover { color: #fff; transform: translateY(-1px); }
[data-testid="stBaseButton-pillsActive"] p, [data-testid="stBaseButton-pills"] p { font-size: 13px; }
[data-baseweb="tab-list"] {
  gap: 4px; padding: 4px; border-radius: 12px; width: fit-content;
  background: rgba(0, 0, 0, .18); box-shadow: inset 0 1px 3px rgba(0, 0, 0, .4), 0 1px 0 rgba(255, 246, 236, .05);
}
[data-baseweb="tab"] { height: 32px; padding: 0 16px; border-radius: 9px; background: transparent; transition: background .3s, box-shadow .3s; }
[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(180deg, rgba(255, 246, 236, .12), rgba(255, 246, 236, .05));
  box-shadow: inset 0 1px 0 rgba(255, 246, 236, .12), 0 2px 6px rgba(0, 0, 0, .35);
}
[data-baseweb="tab"][aria-selected="true"] p { color: var(--text); }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
[data-testid="stDownloadButton"] button {
  border: 0; border-radius: 10px; padding: 10px 22px; color: #fff; font-weight: 600;
  background: linear-gradient(180deg, var(--red-2), #a5301f);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .2), 0 10px 22px -10px rgba(192, 57, 43, .8);
  transition: transform .25s var(--ease), box-shadow .25s;
}
[data-testid="stDownloadButton"] button:hover { transform: translateY(-2px); color: #fff;
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, .22), 0 14px 26px -10px rgba(192, 57, 43, .9); }

/* ---------- 背景のニューラルネットワーク（CSS の 3D 表示だけで動かす。JavaScript は使わない） ----------
   入れ子の役割: .ux-net（画面に固定・遠近感・全体の薄さ）> 傾き＋ゆらぎ > 回転 > ノードと結線 */
[data-testid="stElementContainer"]:has(.ux-net) { position: absolute; width: 0; height: 0; }  /* 行の隙間を作らない */
[data-testid="stMainBlockContainer"] { isolation: isolate; }  /* 背景を「中身の後ろ」に置くための基準 */
.ux-net {
  position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden;
  perspective: 1100px; perspective-origin: 76% 20%;
  opacity: .55;
  -webkit-mask-image: radial-gradient(55% 60% at 76% 20%, #000 40%, transparent 100%);
          mask-image: radial-gradient(55% 60% at 76% 20%, #000 40%, transparent 100%);
  animation: ux-net-in 3s var(--ease) both;
}
.ux-net-tilt, .ux-net-spin, .ux-net-edge { transform-style: preserve-3d; }
.ux-net-tilt { position: absolute; left: 76%; top: 20%; rotate: x -14deg; scale: .85; animation: ux-net-bob 14s ease-in-out infinite; }
.ux-net-spin { animation: ux-net-spin 90s linear infinite; }
/* 結線：細い面を十字に 2 枚重ね、どの角度から見ても線が消えないようにする */
.ux-net-edge { position: absolute; left: 0; top: 0; height: 1px; transform-origin: 0 50%; }
.ux-net-edge::before, .ux-net-edge::after {
  content: ""; position: absolute; inset: 0;
  background: linear-gradient(90deg, rgba(214, 200, 186, .06), rgba(214, 200, 186, .3), rgba(214, 200, 186, .06));
}
.ux-net-edge::after { rotate: x 90deg; }
/* 結線の上を流れる光（左の層から右の層へ「信号が伝わる」イメージ） */
.ux-net-edge i {
  position: absolute; left: 0; top: -1px; width: 46px; height: 3px; border-radius: 3px;
  background: linear-gradient(90deg, transparent, rgba(255, 240, 226, .85), transparent);
  opacity: 0; animation: ux-net-flow 7s var(--delay) linear infinite;
}
.ux-net-edge.is-hot i { background: linear-gradient(90deg, transparent, rgba(217, 87, 74, .95), transparent); }
/* ノード：回転と逆向きに回して、いつも正面を向いた「光る球」に見せる */
.ux-net-node { position: absolute; left: 0; top: 0; transform-style: preserve-3d; }
.ux-net-node b {
  position: absolute; width: var(--s); height: var(--s); margin: calc(var(--s) / -2) 0 0 calc(var(--s) / -2);
  border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #fff8f0, #c9beb3 45%, rgba(156, 143, 132, .2) 72%, transparent 74%);
  box-shadow: 0 0 14px rgba(236, 225, 214, .35);
  animation: ux-net-face 90s linear infinite, ux-net-glow 5s var(--delay) ease-in-out infinite;
}
.ux-net-node.is-out b {
  background: radial-gradient(circle at 35% 30%, #ffd9d2, var(--red-2) 45%, rgba(192, 57, 43, .2) 72%, transparent 74%);
  box-shadow: 0 0 18px rgba(217, 87, 74, .55);
}
@keyframes ux-net-in   { from { opacity: 0; } }
@keyframes ux-net-bob  { 50% { translate: 0 -18px; } }
@keyframes ux-net-spin { from { rotate: y 0deg; }  to { rotate: y 360deg; } }
@keyframes ux-net-face { from { rotate: y 0deg; }  to { rotate: y -360deg; } }
@keyframes ux-net-glow { 50% { opacity: .45; } }
@keyframes ux-net-flow {
  0%   { opacity: 0; translate: -46px 0; }
  4%   { opacity: 1; }
  26%  { opacity: 1; }
  30%  { opacity: 0; translate: var(--L) 0; }
  100% { opacity: 0; translate: var(--L) 0; }
}
@media (max-width: 760px) {
  .ux-net { perspective-origin: 50% 22%; -webkit-mask-image: none; mask-image: none; opacity: .5; }
  .ux-net-tilt { left: 50%; top: 22%; scale: .5; }
}

/* 動きを減らす設定の人には、アニメーションを止める */
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""


def html_neural_bg(seed: int = 7) -> str:
    """背景に浮かべる 3D のニューラルネットワーク（装飾。データとは関係ない）。

    ノードの 3D 座標と、結線を「始点から終点へ向ける角度」を Python で計算して HTML にする。
    seed を固定しているので毎回同じ HTML になり、画面が描き直されても回転が途切れない。
    """
    rng = random.Random(seed)
    layers = [4, 7, 8, 6, 2]  # 入力層 → 隠れ層 → 出力層（出力の 2 つは「合格／不合格」のイメージで赤）
    gap = 230
    points = []  # 層ごとの (x, y, z)
    for li, n in enumerate(layers):
        x = (li - (len(layers) - 1) / 2) * gap
        radius = 34 + n * 20
        offset = rng.uniform(0, math.tau)
        layer = []
        for k in range(n):
            angle = offset + math.tau * k / n
            layer.append((
                x + rng.uniform(-14, 14),
                radius * math.cos(angle) + rng.uniform(-10, 10),
                radius * math.sin(angle) + rng.uniform(-10, 10),
            ))
        points.append(layer)

    parts = []
    for li in range(len(layers) - 1):
        for a in points[li]:
            for b in points[li + 1]:
                if rng.random() > 0.5:  # 全部つなぐと線が多すぎるので、半分くらいにする
                    continue
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                length = math.sqrt(dx * dx + dy * dy + dz * dz)
                yaw = math.degrees(math.atan2(-dz, dx))      # 水平方向の向き
                pitch = math.degrees(math.asin(dy / length))  # 上下の傾き
                pulse, hot = "", ""
                if rng.random() < 0.45:  # 一部の線にだけ、光の粒を流す
                    delay = li * 1.6 + rng.uniform(0, 7)
                    pulse = f'<i style="--delay:{delay:.2f}s"></i>'
                    hot = " is-hot" if rng.random() < 0.12 else ""
                parts.append(
                    f'<span class="ux-net-edge{hot}" style="width:{length:.0f}px;--L:{length:.0f}px;'
                    f"transform:translate3d({a[0]:.0f}px,{a[1]:.0f}px,{a[2]:.0f}px) "
                    f'rotateY({yaw:.1f}deg) rotateZ({pitch:.1f}deg)">{pulse}</span>'
                )
    for li, layer in enumerate(points):
        out = " is-out" if li == len(layers) - 1 else ""
        for x, y, z in layer:
            size = 12 if out else rng.choice([7, 8, 9, 10])
            parts.append(
                f'<span class="ux-net-node{out}" style="transform:translate3d({x:.0f}px,{y:.0f}px,{z:.0f}px)">'
                f'<b style="--s:{size}px;--delay:{rng.uniform(0, 5):.2f}s"></b></span>'
            )
    return (
        '<div class="ux-net" aria-hidden="true"><div class="ux-net-tilt"><div class="ux-net-spin">'
        + "".join(parts)
        + "</div></div></div>"
    )


NEURAL_BG = html_neural_bg()  # 一度だけ作って使い回す


def _num(value: float, digits: int = 1) -> tuple[int, str]:
    """50.9 → (50, ".9")。整数部分はカウントアップ、小数部分はそのまま表示するために分ける。"""
    text = f"{value:.{digits}f}"
    whole, _, frac = text.partition(".")
    return int(whole), (f".{frac}" if frac else "")


def html_hero(title: str, dataset: str, chips: list[tuple[str, str]]) -> str:
    """ページ上部の見出し。chips は (項目名, 選んだ値) のリスト。"""
    if chips:
        chip_html = "".join(
            f'<span class="ux-chip" style="--d:{0.15 + i * 0.06:.2f}s"><b>{escape(k)}</b>{escape(v)}</span>'
            for i, (k, v) in enumerate(chips)
        )
    else:
        chip_html = '<span class="ux-chip"><b>絞り込み</b>なし（全件）</span>'
    return f"""
<div class="ux-hero">
  <h1 class="ux-title">{escape(title)}</h1>
  <p class="ux-sub">サイドバーの絞り込みに合わせて、すべての数字とグラフがその場で描き直されます。</p>
  <div class="ux-chips">{chip_html}</div>
</div>"""


def html_section_head(title: str, sub: str = "") -> str:
    return (
        f'<div class="ux-head"><h3>{escape(title)}</h3><span>{escape(sub)}</span></div>'
    )


def html_side_count(n: int, total: int, unit: str) -> str:
    share = n / total * 100 if total else 0
    return f"""
<div class="ux-side-count">
  <b>{n:,}</b><span>/ {total:,} {escape(unit)}</span>
  <div class="ux-mini"><i style="--w:{share:.1f}%"></i></div>
</div>"""


def html_kpis_student(k: dict, total: int) -> str:
    """Q3: 受講生データの KPI カード4枚。"""
    n = k["受講生数"]
    cards = []

    share = n / total * 100 if total else 0
    cards.append(f"""
<div class="ux-card" style="--accent:var(--grey-2);--d:0s">
  <div class="ux-kpi-label">受講生数</div>
  <div class="ux-kpi-value">{n:,}<small>人</small></div>
  <div class="ux-mini"><i style="--w:{share:.1f}%"></i></div>
  <div class="ux-kpi-foot">全体 {total:,} 人のうち {share:.1f}%</div>
</div>""")

    rate = k["合格率"]
    if rate is None:
        rate_html, ring = "-", ""
    else:
        whole, frac = _num(rate)
        rate_html = f'<span class="ux-count" style="--to:{whole};--d:.08s"></span>{frac}<small>%</small>'
        ring = f'<div class="ux-ring" style="--to-p:{rate:.1f};--d:.08s"></div>'
    cards.append(f"""
<div class="ux-card is-key" style="--accent:var(--red);--d:.08s">
  {ring}
  <div class="ux-kpi-label">合格率</div>
  <div class="ux-kpi-value">{rate_html}</div>
  <div class="ux-kpi-foot">優秀合格・合格の割合</div>
</div>""")

    score = k["平均点"]
    if score is None:
        score_html, bar = "-", ""
    else:
        whole, frac = _num(score)
        score_html = f'<span class="ux-count" style="--to:{whole};--d:.16s"></span>{frac}<small>点</small>'
        bar = f'<div class="ux-mini"><i style="--w:{score:.1f}%;--d:.16s"></i></div>'
    cards.append(f"""
<div class="ux-card" style="--accent:var(--grey-2);--d:.16s">
  <div class="ux-kpi-label">平均点</div>
  <div class="ux-kpi-value">{score_html}</div>
  {bar}
  <div class="ux-kpi-foot">課題の提出がある人の平均（100点満点）</div>
</div>""")

    clicks = k["平均クリック"]
    clicks_html = "-" if clicks is None else f"{clicks:,.0f}<small>回</small>"
    cards.append(f"""
<div class="ux-card" style="--accent:var(--grey-2);--d:.24s">
  <div class="ux-kpi-label">平均クリック</div>
  <div class="ux-kpi-value">{clicks_html}</div>
  <div class="ux-kpi-foot">学習ログのある人（データサイエンス基礎のみ）</div>
</div>""")
    return f'<div class="ux-kpis">{"".join(cards)}</div>'


def html_count_card(n: int, total: int, unit: str) -> str:
    """合否などの列がないデータ（売上など）用の件数カード。"""
    share = n / total * 100 if total else 0
    return f"""
<div class="ux-kpis">
  <div class="ux-card" style="--accent:var(--grey-2);--d:0s">
    <div class="ux-kpi-label">件数</div>
    <div class="ux-kpi-value">{n:,}<small>{escape(unit)}</small></div>
    <div class="ux-mini"><i style="--w:{share:.1f}%"></i></div>
    <div class="ux-kpi-foot">全体 {total:,} {escape(unit)}のうち {share:.1f}%</div>
  </div>
</div>"""


def html_rate_bars(rates: pd.DataFrame, col: str, overall: float | None) -> str:
    """Q4: 合格率の横棒グラフ。棒は左から伸び、点線は絞り込み全体の合格率（平均）。"""
    rows = []
    if overall is not None:  # 一番上に、平均値をうっすら表示する行（棒と同じ列幅で位置をそろえる）
        rows.append(f"""
<div class="ux-avg-row">
  <div></div>
  <div class="ux-avg-label" style="--avg:{overall:.1f}%"><span>平均 {overall:.1f}%</span></div>
  <div></div>
</div>""")
    for i, r in enumerate(rates.itertuples(index=False)):
        label = escape(str(getattr(r, col)))
        n, passed, rate = int(r.受講生数), int(r.合格者数), float(r.合格率)
        small = "<em>少人数</em>" if n < 30 else ""
        avg = (
            f'<div class="ux-avg" style="--avg:{overall:.1f}%"></div>'
            if overall is not None
            else ""
        )
        rows.append(f"""
<div class="ux-row" style="--w:{rate:.1f}%;--d:{i * 0.07:.2f}s" data-tip="受講生 {n:,}人 ／ 合格 {passed:,}人">
  <div class="ux-label">{label}{small}</div>
  <div class="ux-track"><div class="ux-fill"></div>{avg}</div>
  <div class="ux-val">{rate:.1f}<small>%</small></div>
</div>""")
    legend = (
        f'<div class="ux-legend-avg"><i></i>平均（絞り込み全体の合格率 {overall:.1f}%） ・ 棒にマウスを乗せると人数が出ます ・ 30人未満は「少人数」</div>'
        if overall is not None
        else ""
    )
    return f'<div class="ux-bars">{"".join(rows)}</div>{legend}'


def html_donut(breakdown: pd.DataFrame) -> str:
    """Q5: 最終結果の内訳のドーナツ。輪が時計回りに描かれていく。"""
    total = int(breakdown["人数"].sum())
    if total == 0:
        return '<div class="ux-empty">表示できるデータがありません。</div>'
    stops, start, items = [], 0.0, []
    for i, r in enumerate(breakdown.itertuples(index=False)):
        name, count = str(r.最終結果), int(r.人数)
        pct = count / total * 100
        color = RESULT_COLORS.get(name, "#9c8f84")
        stops.append(f"{color} {start:.2f}% {start + pct:.2f}%")
        start += pct
        items.append(
            f'<li style="--c:{color};--d:{0.4 + i * 0.1:.2f}s"><i></i>{escape(name)}<b>{count:,}</b><em>{pct:.1f}%</em></li>'
        )
    gradient = f"conic-gradient({', '.join(stops)})"
    return f"""
<div class="ux-donut-wrap">
  <div class="ux-donut">
    <div class="ux-donut-ring" style="--g:{gradient}"></div>
    <div class="ux-donut-hole"><b>{total:,}</b><span>人</span></div>
  </div>
  <ul class="ux-legend">{"".join(items)}</ul>
</div>"""


def html_clicks(clicks: pd.DataFrame) -> str:
    """Q5: 学習量と合否の縦棒。棒が下から伸び、点線は対象者全体の平均。"""
    top = float(clicks["平均総クリック数"].max()) or 1.0
    scale = 0.8  # 一番高い棒をグラフの高さの 80% にして、上に数字を置く余白を作る
    # 強調したい「合格」だけ赤。(下側の色, 上側の色) でうっすらグラデーションにする
    colors = {"合格": ("#a5301f", "#d9574a"), "非合格": ("#5b514a", "#8a7e75")}
    cols, labels = [], []
    for i, r in enumerate(clicks.itertuples(index=False)):
        name, n, avg = str(r.合否), int(r.人数), float(r.平均総クリック数)
        c, c2 = colors.get(name, ("#6b6058", "#9c8f84"))
        cols.append(f"""
<div class="ux-col" style="--h:{avg / top * 100 * scale:.1f}%;--c:{c};--c2:{c2};--d:{i * 0.15:.2f}s">
  <div class="ux-col-val">{avg:,.0f}<small>回</small></div>
  <div class="ux-col-bar"></div>
</div>""")
        labels.append(f"<div>{escape(name)}<small>{n:,}人</small></div>")

    # 平均（対象者全体の1人あたり総クリック数）＝ 人数で重み付けした平均
    total_n = int(clicks["人数"].sum())
    overall = float((clicks["人数"] * clicks["平均総クリック数"]).sum() / total_n) if total_n else None
    avg_line = (
        f'<div class="ux-cavg" style="--avgh:{overall / top * 100 * scale:.1f}%"><span>平均 {overall:,.0f}回</span></div>'
        if overall is not None
        else ""
    )

    values = dict(zip(clicks["合否"], clicks["平均総クリック数"]))
    insight = ""
    if values.get("合格") and values.get("非合格"):
        ratio = values["合格"] / values["非合格"]
        insight = f'<div class="ux-insight">合格した人は、そうでない人の <b>{ratio:.1f} 倍</b> 学習ページをクリックしています。</div>'
    return (
        f'<div class="ux-cplot">{avg_line}{"".join(cols)}</div>'
        f'<div class="ux-clabels">{"".join(labels)}</div>{insight}'
    )


# ---- 画面（Streamlit）----------------------------------------------------


def main():
    config = DATASETS[DATASET]
    st.set_page_config(page_title=config["title"], layout="wide")
    st.html(STYLE + NEURAL_BG)  # デザイン（CSS）と、背景の 3D ネットワークを読み込む

    # ① データを用意する（どのデータを読むかは DATASET の設定で決まる）
    df = get_data(DATASET)
    unit = config["unit"]

    # ② Q2: サイドバーで絞り込みを選んでもらう（Q8: 列名は設定から受け取る。選択肢はデータから作る）
    st.sidebar.html('<div class="ux-side-title">FILTERS ・ 絞り込み</div>')
    selections, chips = {}, []
    for col, label, kind in config["filters"]:
        options = sorted(df[col].unique())
        # st.pills: 選択肢を並べて、クリックで選ぶ／もう一度クリックで外す
        # single は 選んだ値 か None、multi は 選んだ値のリスト を返す（None・空リストは絞り込まない）
        choice = st.sidebar.pills(
            label, options, selection_mode=kind, key=f"filter-{DATASET}-{col}"
        )
        if kind == "single" and choice is not None:
            chips.append((label, str(choice)))
        elif kind == "multi" and choice:
            chips.append((label, "・".join(map(str, choice))))
        selections[col] = choice
    st.sidebar.html('<div class="ux-side-hint">クリックで選択・もう一度クリックで解除。何も選ばなければ「すべて」です。</div>')

    # ③ 絞り込みの計算は filter_rows に任せる
    filtered = filter_rows(df, selections)

    # ④ 結果を見せる
    st.sidebar.html(html_side_count(len(filtered), len(df), unit))
    st.html(html_hero(config["title"], DATASET, chips))
    if filtered.empty:
        st.html(
            '<div class="ux-empty">条件に合うデータがありません。絞り込みを変えてください。</div>'
        )

    # 合格率などの受講生専用の表示は、必要な列がそろっているデータのときだけ出す
    if STUDENT_COLUMNS <= set(df.columns):
        show_student_sections(filtered, total=len(df))
    else:
        st.html(html_count_card(len(filtered), len(df), unit))
        st.html(
            '<div class="ux-note">このデータには合否・点数・学習ログの列がないため、合格率などのグラフは表示しません。</div>'
        )

    show_table_and_download(filtered, unit)


def show_student_sections(filtered, total: int):
    """Q3〜Q5: 受講生データ専用の表示（主要指標・切り口別の合格率・内訳・学習量）。"""
    # ⑤ Q3: 主要指標（計算は kpis に任せ、None は「-」と表示する）
    k = kpis(filtered)
    st.html(html_kpis_student(k, total))

    # ⑥ Q4: 合格率を「講座別・学歴別・年代別」の3つの切り口で見せる（タブで切り替え）
    with st.container(key="panel-rates"):
        st.html(html_section_head("切り口別の合格率", "タブで切り口を切り替え"))
        views = [
            ("講座別", "講座名", True),  # 合格率の高い順に並べる
            ("学歴別", "学歴", True),
            ("年代別", "年代", False),  # 年代は若い順のまま
        ]
        tabs = st.tabs([title for title, _, _ in views])
        for tab, (title, col, sort_desc) in zip(tabs, views):
            with tab:
                rates = pass_rate_by(filtered, col)  # 計算は pass_rate_by に任せる
                if rates.empty:
                    st.html(
                        '<div class="ux-empty">表示できるデータがありません。</div>'
                    )
                    continue
                if sort_desc:
                    rates = rates.sort_values("合格率", ascending=False)
                st.html(html_rate_bars(rates, col, k["合格率"]))

    # ⑦ Q5: 最終結果の内訳と、学習量と合否を左右に並べる
    left, right = st.columns(2, gap="medium")
    with left:
        with st.container(key="panel-results"):
            st.html(html_section_head("最終結果の内訳", "途中退会を含む"))
            st.html(html_donut(result_breakdown(filtered)))
    with right:
        with st.container(key="panel-clicks"):
            st.html(html_section_head("学習量と合否", "合格・非合格の平均総クリック数"))
            clicks = clicks_by_pass(filtered)  # 計算は clicks_by_pass に任せる
            if clicks.empty:
                st.html('<div class="ux-empty">学習ログのある受講生がいません。</div>')
            else:
                st.html(html_clicks(clicks))
                st.html(
                    f'<div class="ux-note">学習ログのある受講生 {int(clicks["人数"].sum()):,} 人が対象です（データサイエンス基礎のみ）。</div>'
                )


def show_table_and_download(filtered, unit):
    """Q6: 絞り込んだ一覧と CSV ダウンロード（どのデータでも使える）。"""
    with st.container(key="panel-table"):
        st.html(
            html_section_head(
                "一覧",
                f"{len(filtered):,} {unit} ・ 列名をクリックすると並べ替えられます",
            )
        )
        st.dataframe(
            filtered,
            hide_index=True,
            width="stretch",
            column_config={
                "受講生ID": st.column_config.NumberColumn(
                    format="%d"
                ),  # 桁区切りのカンマを付けない
                "平均点": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.download_button(
            label="この一覧を CSV でダウンロード",
            data=to_csv_bytes(filtered),  # utf-8-sig への変換は to_csv_bytes に任せる
            file_name=f"{DATASET}一覧.csv",
            mime="text/csv",
            disabled=filtered.empty,  # 0件のときは押せないようにする
        )

    # TODO(Q7): get_data() の @st.cache_data を外して重さを比べ、確かめたら付け直す


def debug_print():
    """python app/app.py（VSCode のデバッグ実行）のときに、load_data の結果をターミナルに出す。"""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)

    df = load_data()
    print("=== 形（行数, 列数）===")
    print(df.shape)
    print("\n=== 受講生IDは重複なし？ ===")
    print(df["受講生ID"].is_unique)
    print("\n=== 先頭5行 ===")
    print(df.head())
    print("\n=== 列ごとの欠損数 ===")
    print(df.isna().sum())
    print("\n=== 追加した列の要約 ===")
    print(df[["平均点", "課題提出数", "総クリック数"]].describe())
    print("\n=== 合格フラグの件数 ===")
    print(df["合格フラグ"].value_counts())
    print(
        "\n=== 講座ごとの 総クリック数 の欠損数（データサイエンス基礎だけ 0 になるはず）==="
    )
    print(df.groupby("講座名")["総クリック数"].apply(lambda s: s.isna().sum()))

    print("\n=== Q2: filter_rows の確認（人数）===")
    print(
        "すべて・すべて・すべて        :",
        len(filter_rows(df, {"講座名": ALL, "年代": ALL, "学歴": ALL})),
    )  # 3000
    print(
        "空リスト×3                    :",
        len(filter_rows(df, {"講座名": [], "年代": [], "学歴": []})),
    )  # 3000
    print(
        "データサイエンス基礎           :",
        len(
            filter_rows(df, {"講座名": "データサイエンス基礎", "年代": ALL, "学歴": []})
        ),
    )
    print(
        "DS基礎 × 20〜34歳 × 大卒      :",
        len(
            filter_rows(
                df,
                {
                    "講座名": "データサイエンス基礎",
                    "年代": ["20〜34歳"],
                    "学歴": ["大卒"],
                },
            )
        ),
    )
    print(
        "該当なし（0人になるはず）      :",
        len(
            filter_rows(
                df,
                {
                    "講座名": "マーケティング分析",
                    "年代": ["55歳以上"],
                    "学歴": ["大学院卒"],
                },
            )
        ),
    )

    print("\n=== Q3: kpis の確認 ===")
    print("全体                :", kpis(df))
    print(
        "データサイエンス基礎 :",
        kpis(
            filter_rows(df, {"講座名": "データサイエンス基礎", "年代": ALL, "学歴": []})
        ),
    )
    print(
        "統計学入門（ログなし）:",
        kpis(filter_rows(df, {"講座名": "統計学入門", "年代": ALL, "学歴": []})),
    )  # 平均クリック None
    print(
        "0人                 :",
        kpis(
            filter_rows(
                df,
                {
                    "講座名": "マーケティング分析",
                    "年代": ["55歳以上"],
                    "学歴": ["大学院卒"],
                },
            )
        ),
    )

    print("\n=== Q4: pass_rate_by の確認 ===")
    for col in ["講座名", "学歴", "年代"]:
        print(pass_rate_by(df, col), "\n")
    print(
        "0人のとき:",
        pass_rate_by(
            filter_rows(
                df,
                {
                    "講座名": "マーケティング分析",
                    "年代": ["55歳以上"],
                    "学歴": ["大学院卒"],
                },
            ),
            "講座名",
        ),
    )

    print("\n=== Q5: result_breakdown / clicks_by_pass の確認 ===")
    print(result_breakdown(df), "\n")
    print(clicks_by_pass(df), "\n")
    print(
        "統計学入門（ログなし）→ 空になるはず:",
        clicks_by_pass(
            filter_rows(df, {"講座名": "統計学入門", "年代": ALL, "学歴": []})
        ).empty,
    )

    print("\n=== Q6: to_csv_bytes の確認 ===")
    data = to_csv_bytes(
        filter_rows(df, {"講座名": "データサイエンス基礎", "年代": ALL, "学歴": []})
    )
    print("先頭に BOM が付いている？:", data.startswith(b"\xef\xbb\xbf"))
    print("先頭2行:", data.decode("utf-8-sig").splitlines()[:2])

    print("\n=== Q8: 列名の違う CSV（売上データ）でも同じ関数が動くか ===")
    sales = read_table("売上データ.csv")  # ファイル名を外から渡す
    print("売上データの列:", list(sales.columns))
    # 同じ filter_rows に、売上データ用の列名を渡す
    picked = filter_rows(sales, {"商品名": ["金"], "担当者": ["田中聡"]})
    print(f"商品名=金 × 担当者=田中聡: {len(picked)} 件 ／ 全体 {len(sales)} 件")
    print(picked.head())
    print(
        "空リストなら絞らない:",
        len(filter_rows(sales, {"商品名": [], "支払方法": ALL})),
        "件",
    )


if __name__ == "__main__":
    from streamlit.runtime import exists as running_in_streamlit

    if running_in_streamlit():
        main()  # streamlit run app/app.py のとき：画面を表示
    else:
        debug_print()  # python app/app.py / デバッグ実行のとき：ターミナルに確認用の出力
