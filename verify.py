# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2"]
# ///
"""保存済みのAIの回答を採点し直し、記事に載せた数値を再計算する（LLMは不要）。

正解は data/items.csv から計算し直すので、保存済みの採点結果には頼らない。

使い方:
    uv run verify.py
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from pathlib import Path

import pandas as pd

from questions import QUESTIONS, score

HERE = Path(__file__).parent
DF = pd.read_csv(HERE / "data" / "items.csv")
BY_ID = {q.qid: q for q in QUESTIONS}


def load(name: str) -> list[dict]:
    """1回の実行結果を読み、AIの回答の原文から採点し直す。"""
    data = json.loads((HERE / "results" / f"{name}.json").read_text(encoding="utf-8"))
    size = data["meta"]["batch_size"]
    qids = data["meta"].get("questions") or list(BY_ID)
    out = []
    for r in data["records"]:
        chunk = DF.iloc[r["batch"] * size:(r["batch"] + 1) * size].reset_index(drop=True)
        try:
            answers = json.loads(re.search(r"\{.*\}", r["text"], flags=re.S).group())
        except (AttributeError, json.JSONDecodeError):
            answers = {}
        out.append({**r, "ids": list(chunk["item_id"]),
                    "s": {q: score(BY_ID[q], BY_ID[q].answer(chunk), answers.get(q)) for q in qids}})
    return out


def total(recs: list[dict]) -> str:
    s = [x for r in recs for x in r["s"].values()]
    return f"{sum(x['correct'] for x in s)}/{len(s)}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    recs = load("run_20261221_220628")
    print("■ 集計（800品目、20品目×40回、9問）")
    print(f"正解: {total(recs)}")
    for qid, label in (("q1", "売上合計"), ("q2", "返品を除いた利益")):
        s = [r["s"][qid] for r in recs]
        err = [abs(x["rel_error"]) for x in s if "rel_error" in x]
        print(f"{label}の誤差: 中央値 {st.median(err):.1%} / 最大 {max(err):.0%} / ±5%以内 {sum(e <= 0.05 for e in err)}/{len(s)}回")
    wrong = [x for x in (r["s"]["q1"] for r in recs) if not x["correct"]]
    same = sum(x["parsed"] is not None and len(str(int(abs(x["parsed"])))) == len(str(abs(x["truth"]))) for x in wrong)
    print(f"売上合計の誤答のうち、正解と桁数が同じ: {same}/{len(wrong)}")
    s = [r["s"]["q7"] for r in recs]
    print(f"返品率5%以上: AIが挙げた{sum(len(set(x['parsed'])) for x in s)}品目のうち、条件に合わないもの {sum(len(x['extra']) for x in s)}")
    ai = sum(bool(r["s"]["q5"]["parsed"]) and r["s"]["q5"]["parsed"][0] in r["ids"][-3:] for r in recs)
    tr = sum(r["s"]["q5"]["truth"] in r["ids"][-3:] for r in recs)
    print(f"利益率が最低の品目: 最後の3行から選んだ回 {ai}/{len(recs)}（正解が最後の3行にある回 {tr}）")

    off = load("run_20261221_230850")
    on = load("run_20261221_231554") + load("run_20261221_232903")
    print("\n■ 思考モードの比較（同じ20品目、2問×3回）")
    for label, rs in (("なし", off), ("あり", on)):
        tok, sec = (st.mean(r[k] for r in rs) for k in ("output_tokens", "seconds"))
        gaps = ", ".join(f"{r['s']['q1']['rel_error']:+.1%}" for r in rs)
        print(f"思考モード{label}: 正解 {total(rs)} / 出力 {tok:,.0f}トークン / {sec:.1f}秒 / 売上合計のずれ {gaps}"
              f" / 考えた文字数 {[r['thinking_chars'] for r in rs]}")
    ratio = [st.mean(r[k] for r in on) / st.mean(r[k] for r in off) for k in ("output_tokens", "seconds")]
    print(f"思考モードあり ÷ なし: 出力トークン {ratio[0]:.0f}倍 / 時間 {ratio[1]:.0f}倍")

    print(f"\n■ 参考: 同じ20品目を9問×3回（思考モードなし） 正解 {total(load('run_20261221_205140'))}")


if __name__ == "__main__":
    main()
