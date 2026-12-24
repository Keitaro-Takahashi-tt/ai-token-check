"""照合に使う質問と、pandasによる正解の計算・採点ロジック。

質問はどれも「答えが一意に決まる」ものに限定している。
AIの回答と、pandasで計算した正解を機械的に突き合わせるため。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

import pandas as pd

# 数値問題で「正解」とみなす相対誤差（0.5%）
NUMBER_TOLERANCE = 0.005


@dataclass
class Question:
    qid: str
    kind: str  # "number" | "count" | "item" | "set" | "ranked"
    text: Callable[[pd.DataFrame], str]
    answer: Callable[[pd.DataFrame], Any]
    hint: str  # 回答形式の指示


def _main_category(df: pd.DataFrame) -> str:
    return df["category"].value_counts().idxmax()


def _net_profit(df: pd.DataFrame) -> pd.Series:
    return (df["unit_price"] - df["cost_price"]) * (df["sales_qty_this_month"] - df["returns_qty"])


def _mom_growth(df: pd.DataFrame) -> pd.Series:
    base = df["sales_amount_last_month"].where(df["sales_amount_last_month"] > 0)
    return df["sales_amount_this_month"] / base - 1


QUESTIONS: list[Question] = [
    Question(
        "q1", "number",
        lambda d: "今月の売上金額（sales_amount_this_month）の合計はいくらですか。",
        lambda d: int(d["sales_amount_this_month"].sum()),
        "整数（円）",
    ),
    Question(
        "q2", "number",
        lambda d: "返品を除いた今月の粗利の合計はいくらですか。粗利 =（unit_price − cost_price）×（sales_qty_this_month − returns_qty）とします。",
        lambda d: int(_net_profit(d).sum()),
        "整数（円）",
    ),
    Question(
        "q3", "item",
        lambda d: "今月の売上金額の前月比（今月 ÷ 前月 − 1）が最も大きい品目はどれですか。前月の売上金額が0の品目は除きます。",
        lambda d: d.loc[_mom_growth(d).idxmax(), "item_id"],
        "item_id（例: P0001）",
    ),
    Question(
        "q4", "count",
        lambda d: "在庫数（stock_qty）が発注点（reorder_point）を下回っている品目はいくつありますか。",
        lambda d: int((d["stock_qty"] < d["reorder_point"]).sum()),
        "整数（品目数）",
    ),
    Question(
        "q5", "item",
        lambda d: "粗利率（(unit_price − cost_price) ÷ unit_price）が最も低い品目はどれですか。",
        lambda d: d.loc[((d["unit_price"] - d["cost_price"]) / d["unit_price"]).idxmin(), "item_id"],
        "item_id",
    ),
    Question(
        "q6", "number",
        lambda d: f"カテゴリが「{_main_category(d)}」の品目の、今月の売上金額の合計はいくらですか。",
        lambda d: int(d.loc[d["category"] == _main_category(d), "sales_amount_this_month"].sum()),
        "整数（円）",
    ),
    Question(
        "q7", "set",
        lambda d: "返品率（returns_qty ÷ sales_qty_this_month）が5%以上の品目をすべて挙げてください。今月の販売数が0の品目は除きます。",
        lambda d: sorted(
            d.loc[(d["sales_qty_this_month"] > 0) & (d["returns_qty"] / d["sales_qty_this_month"].where(d["sales_qty_this_month"] > 0) >= 0.05), "item_id"]
        ),
        "item_id の配列（該当なしなら空配列）",
    ),
    Question(
        "q8", "ranked",
        lambda d: "今月の売上金額が大きい順に、上位3品目を挙げてください。",
        lambda d: list(d.sort_values("sales_amount_this_month", ascending=False)["item_id"].head(3)),
        "item_id の配列（1位から順に3つ）",
    ),
    Question(
        "q9", "number",
        lambda d: "全品目合計の今月の売上金額は、前年同月（sales_amount_same_month_last_year の合計）に比べて何%増減していますか。",
        lambda d: round((d["sales_amount_this_month"].sum() / d["sales_amount_same_month_last_year"].sum() - 1) * 100, 1),
        "数値（%、小数第1位まで。減少ならマイナス）",
    ),
]


# ---------- 回答の正規化 ----------

_ID_RE = re.compile(r"P\d{4}")


def _to_number(v: Any) -> float | None:
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.replace(",", "").replace("円", "").replace("%", "").strip()
        m = re.search(r"-?\d+(\.\d+)?", s)
        return float(m.group()) if m else None
    return None


def _to_ids(v: Any) -> list[str]:
    if isinstance(v, list):
        return [i for x in v for i in _ID_RE.findall(str(x))]
    return _ID_RE.findall(str(v)) if v is not None else []


# ---------- 採点 ----------

def score(q: Question, truth: Any, raw: Any) -> dict:
    """1問を採点し、correct（正誤）と補足情報を返す。"""
    result: dict[str, Any] = {"qid": q.qid, "kind": q.kind, "truth": truth, "answer": raw}

    if q.kind in ("number", "count"):
        val = _to_number(raw)
        result["parsed"] = val
        if val is None:
            result.update(correct=False, error="回答を数値として読めない")
            return result
        if q.kind == "count":
            result["correct"] = int(round(val)) == truth
            result["abs_error"] = val - truth
        elif q.qid == "q9":  # %ポイントの差で判定（±0.1pt）
            result["abs_error"] = round(val - truth, 2)
            result["correct"] = abs(val - truth) <= 0.1
        else:
            rel = (val - truth) / truth if truth else float("inf")
            result["rel_error"] = rel
            result["correct"] = abs(rel) <= NUMBER_TOLERANCE
        return result

    ids = _to_ids(raw)
    result["parsed"] = ids
    if q.kind == "item":
        result["correct"] = len(ids) >= 1 and ids[0] == truth
    elif q.kind == "set":
        got, exp = set(ids), set(truth)
        result["correct"] = got == exp
        result["missing"] = sorted(exp - got)
        result["extra"] = sorted(got - exp)  # 正解にない品目 = 捏造・誤判定
    elif q.kind == "ranked":
        result["correct"] = ids[:3] == truth
    return result
