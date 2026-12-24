# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "httpx>=0.27"]
# ///
"""AIの回答とpandasの正解を突き合わせる簡易チェック。

20品目ずつに分けてLLMに渡して質問し、正誤を採点する。
既定ではローカルの Ollama を呼び出す。

使い方:
    uv run run_check.py --dry-run                      # LLMを呼ばずにプロンプトと正解だけ確認
    uv run run_check.py --model qwen3:8b               # 1バッチ目（20品目）を3回試行
    uv run run_check.py --model qwen3:8b --batches all --repeats 1   # 全40バッチを1回ずつ
    uv run run_check.py --model qwen3:8b --format markdown           # データ形式を変える

OpenAI互換のサーバー（LM Studio など）を使う場合:
    uv run run_check.py --backend openai --base-url http://localhost:1234/v1 --model <モデル名>
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx
import pandas as pd

from questions import QUESTIONS, score

HERE = Path(__file__).parent
TIMEOUT = 900  # 秒。--timeout で上書き

SYSTEM_PROMPT = (
    "あなたは売上データの分析担当です。与えられた品目データだけを根拠に、質問に正確に答えてください。"
    "回答は指定のJSON形式のみで出力し、説明文は付けないでください。"
)


# ---------- プロンプト ----------

def serialize(df: pd.DataFrame, fmt: str) -> str:
    if fmt == "csv":
        return df.to_csv(index=False)
    if fmt == "markdown":
        header = "| " + " | ".join(df.columns) + " |"
        sep = "|" + "---|" * len(df.columns)
        body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
        return "\n".join([header, sep, *body])
    if fmt == "json":
        return df.to_json(orient="records", force_ascii=False)
    raise ValueError(fmt)


def build_prompt(df: pd.DataFrame, fmt: str) -> str:
    qs = "\n".join(f"{q.qid}: {q.text(df)}（回答形式: {q.hint}）" for q in QUESTIONS)
    keys = ", ".join(f'"{q.qid}": ...' for q in QUESTIONS)
    return (
        f"以下は{len(df)}品目の売上データです（形式: {fmt}）。\n\n"
        f"{serialize(df, fmt)}\n\n"
        f"次の質問に答えてください。\n{qs}\n\n"
        f"出力形式: {{{keys}}}"
    )


# ---------- LLM呼び出し ----------

def call_ollama(base_url: str, model: str, prompt: str, num_ctx: int, think: bool | None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"num_ctx": num_ctx, "temperature": 0.7},
    }
    if think is not None:
        body["think"] = think
    t0 = time.perf_counter()
    r = httpx.post(f"{base_url.rstrip('/')}/api/chat", json=body, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    return {
        "text": data["message"]["content"],
        "thinking_chars": len(data["message"].get("thinking") or ""),
        "input_tokens": data.get("prompt_eval_count"),
        "output_tokens": data.get("eval_count"),
        "seconds": time.perf_counter() - t0,
    }


def call_openai_compatible(base_url: str, model: str, prompt: str, api_key: str) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    }
    t0 = time.perf_counter()
    r = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    data = r.json()
    usage = data.get("usage") or {}
    return {
        "text": data["choices"][0]["message"]["content"],
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "seconds": time.perf_counter() - t0,
    }


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)  # 思考過程を出すモデル対策
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.S)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
    return {}


# ---------- 集計・出力 ----------

def summarize(records: list[dict]) -> str:
    lines = ["## 問題別の正答数", "", "| 問題 | 種類 | 正答 / 試行 |", "|---|---|---|"]
    for q in QUESTIONS:
        rs = [s for rec in records for s in rec["scores"] if s["qid"] == q.qid]
        ok = sum(s["correct"] for s in rs)
        lines.append(f"| {q.qid} | {q.kind} | {ok} / {len(rs)} |")

    all_scores = [s for rec in records for s in rec["scores"]]
    total_ok = sum(s["correct"] for s in all_scores)
    lines += ["", f"**全体の正答率: {total_ok} / {len(all_scores)}（{total_ok / max(len(all_scores), 1):.0%}）**", ""]

    # 同じバッチへの複数回試行で答えが揺れたか
    by_batch: dict[int, list[dict]] = {}
    for rec in records:
        by_batch.setdefault(rec["batch"], []).append(rec)
    unstable = []
    for b, recs in by_batch.items():
        if len(recs) < 2:
            continue
        for q in QUESTIONS:
            answers = {json.dumps(s["parsed"], ensure_ascii=False) for r in recs for s in r["scores"] if s["qid"] == q.qid}
            if len(answers) > 1:
                unstable.append(f"バッチ{b} {q.qid}")
    if any(len(v) > 1 for v in by_batch.values()):
        lines += [f"**試行ごとに答えが変わった問題: {len(unstable)}件**" + (f"（{', '.join(unstable)}）" if unstable else ""), ""]

    # 誤答の中身（ずれ幅・捏造）
    wrong = [s for s in all_scores if not s["correct"]]
    if wrong:
        lines += ["## 誤答の内訳", "", "| 問題 | 正解 | AIの回答 | ずれ |", "|---|---|---|---|"]
        for s in wrong[:50]:
            if "rel_error" in s:
                gap = f"{s['rel_error']:+.2%}"
            elif "abs_error" in s:
                gap = f"{s['abs_error']:+}"
            elif s["kind"] == "set":
                gap = f"漏れ{len(s['missing'])} / 余分{len(s['extra'])}"
            else:
                gap = s.get("error", "不一致")
            lines.append(f"| {s['qid']} | {s['truth']} | {s['parsed']} | {gap} |")
        lines.append("")

    toks_in = [r["input_tokens"] for r in records if r.get("input_tokens")]
    toks_out = [r["output_tokens"] for r in records if r.get("output_tokens")]
    secs = [r["seconds"] for r in records if r.get("seconds")]
    if toks_in:
        lines += [
            "## トークンと時間（1回あたり平均）",
            "",
            f"- 入力: {statistics.mean(toks_in):,.0f} トークン",
            f"- 出力: {statistics.mean(toks_out):,.0f} トークン" if toks_out else "- 出力: 不明",
            f"- 時間: {statistics.mean(secs):.1f} 秒",
            f"- 合計: 入力 {sum(toks_in):,} / 出力 {sum(toks_out):,} トークン（{len(records)}回）",
        ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=HERE / "data" / "items.csv")
    p.add_argument("--backend", choices=["ollama", "openai"], default="ollama")
    p.add_argument("--base-url", default=None, help="既定: ollama=http://localhost:11434, openai=http://localhost:1234/v1")
    p.add_argument("--api-key", default="local", help="OpenAI互換サーバー用（ローカルなら任意の文字列でよい）")
    p.add_argument("--model", default=None)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--batches", default="0", help='"0" / "0,5,39" / "all"')
    p.add_argument("--repeats", type=int, default=3, help="同じバッチへの試行回数（答えの揺れを見る）")
    p.add_argument("--format", choices=["csv", "markdown", "json"], default="csv")
    p.add_argument("--num-ctx", type=int, default=16384, help="Ollamaの入力上限。小さいとデータが黙って切り捨てられる")
    p.add_argument("--think", choices=["on", "off"], default=None, help="思考モードを持つモデルで明示的に切り替える")
    p.add_argument("--dry-run", action="store_true", help="LLMを呼ばずにプロンプトと正解を表示")
    p.add_argument("--timeout", type=int, default=900, help="1回の応答を待つ秒数（思考モードでは長めに）")
    p.add_argument("--questions", default=None, help='出題する問題を絞る（例: "q1,q5"）。既定は全9問')
    args = p.parse_args()
    global TIMEOUT
    TIMEOUT = args.timeout
    if args.questions:
        sel = set(args.questions.split(","))
        QUESTIONS[:] = [q for q in QUESTIONS if q.qid in sel]  # 他の関数も同じリストを参照する
        if not QUESTIONS:
            p.error(f"--questions に該当する問題がありません: {args.questions}")

    df = pd.read_csv(args.data)
    n_batches = (len(df) + args.batch_size - 1) // args.batch_size
    batch_ids = range(n_batches) if args.batches == "all" else [int(x) for x in args.batches.split(",")]

    if args.dry_run:
        b = batch_ids[0]
        chunk = df.iloc[b * args.batch_size:(b + 1) * args.batch_size].reset_index(drop=True)
        prompt = build_prompt(chunk, args.format)
        print(prompt)
        print("\n--- 正解（pandas） ---")
        for q in QUESTIONS:
            print(f"{q.qid}: {q.answer(chunk)}")
        print(f"\n（プロンプト文字数: {len(SYSTEM_PROMPT) + len(prompt):,}）")
        return

    if not args.model:
        p.error("--model を指定してください（例: --model qwen3:8b）")
    base_url = args.base_url or ("http://localhost:11434" if args.backend == "ollama" else "http://localhost:1234/v1")
    think = None if args.think is None else args.think == "on"

    records = []
    total = len(batch_ids) * args.repeats
    for i, b in enumerate(batch_ids):
        chunk = df.iloc[b * args.batch_size:(b + 1) * args.batch_size].reset_index(drop=True)
        prompt = build_prompt(chunk, args.format)
        truths = {q.qid: q.answer(chunk) for q in QUESTIONS}
        for r in range(args.repeats):
            n = i * args.repeats + r + 1
            print(f"[{n}/{total}] バッチ{b} 試行{r + 1} ...", end=" ", flush=True)
            if args.backend == "ollama":
                res = call_ollama(base_url, args.model, prompt, args.num_ctx, think)
                if res["input_tokens"] and res["input_tokens"] >= args.num_ctx:
                    print(f"\n  ⚠ 入力が num_ctx（{args.num_ctx}）に達しています。データが切り捨てられた可能性があります。")
            else:
                res = call_openai_compatible(base_url, args.model, prompt, args.api_key)
            answers = parse_json(res["text"])
            scores = [score(q, truths[q.qid], answers.get(q.qid)) for q in QUESTIONS]
            ok = sum(s["correct"] for s in scores)
            print(f"{ok}/{len(scores)} 正解（入力 {res['input_tokens']} トークン, {res['seconds']:.1f}秒）")
            records.append({"batch": b, "repeat": r + 1, **res, "answers": answers, "scores": scores})

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    meta = {
        "model": args.model, "backend": args.backend, "format": args.format,
        "batch_size": args.batch_size, "batches": list(batch_ids), "repeats": args.repeats, "num_ctx": args.num_ctx,
        "think": args.think, "questions": [q.qid for q in QUESTIONS],
    }
    (out_dir / f"run_{stamp}.json").write_text(
        json.dumps({"meta": meta, "records": records}, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    report = f"# 簡易チェック結果\n\n- モデル: {args.model}\n- 形式: {args.format} / {args.batch_size}品目ずつ / バッチ {args.batches} / 試行 {args.repeats}回\n\n" + summarize(records)
    (out_dir / f"run_{stamp}.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"\n結果を results/run_{stamp}.md と .json に保存しました")


if __name__ == "__main__":
    main()
