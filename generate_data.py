# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas>=2.2", "numpy>=1.26"]
# ///
"""合成の売上データ（800品目 × 20項目）を生成する。

品目ごとに20項目を持つ架空データ。
乱数シードを固定しているので、何度実行しても同じデータになる。

使い方:
    uv run generate_data.py              # data/items.csv を生成（800品目）
    uv run generate_data.py --n 2000     # 品目数を変える
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = {
    "飲料": (80, 300),
    "菓子": (100, 400),
    "日用品": (200, 1500),
    "冷凍食品": (250, 800),
    "調味料": (150, 700),
    "乳製品": (120, 500),
    "パン": (100, 350),
    "酒類": (200, 3000),
}
SUPPLIERS = [f"仕入先{c}" for c in "ABCDEFGHIJ"]
NAME_PARTS = ["プレミアム", "やさしい", "濃厚", "まろやか", "徳用", "ミニ", "北海道", "国産", "贅沢", "定番"]


def generate(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cats = rng.choice(list(CATEGORIES), size=n)

    rows = []
    for i in range(n):
        cat = cats[i]
        lo, hi = CATEGORIES[cat]
        unit_price = int(rng.integers(lo, hi) // 10 * 10)
        cost_rate = rng.uniform(0.45, 0.85)
        cost_price = int(round(unit_price * cost_rate))

        qty_last = int(rng.gamma(2.0, 150))
        growth = rng.normal(1.0, 0.25)
        qty_this = max(0, int(qty_last * growth))
        qty_last_year = max(0, int(qty_this * rng.normal(0.95, 0.2)))

        returns = int(rng.binomial(qty_this, rng.uniform(0.0, 0.08))) if qty_this else 0
        stock = int(rng.integers(0, 600))
        reorder = int(rng.integers(30, 200))

        rows.append(
            {
                "item_id": f"P{i + 1:04d}",
                "item_name": f"{rng.choice(NAME_PARTS)}{cat}{i + 1:03d}",
                "category": cat,
                "unit_price": unit_price,
                "cost_price": cost_price,
                "sales_qty_this_month": qty_this,
                "sales_amount_this_month": qty_this * unit_price,
                "sales_qty_last_month": qty_last,
                "sales_amount_last_month": qty_last * unit_price,
                "sales_amount_same_month_last_year": qty_last_year * unit_price,
                "returns_qty": returns,
                "stock_qty": stock,
                "reorder_point": reorder,
                "store_count": int(rng.integers(5, 120)),
                "promo_flag": int(rng.random() < 0.2),
                "launch_date": (date(2018, 1, 1) + timedelta(days=int(rng.integers(0, 2900)))).isoformat(),
                "supplier": rng.choice(SUPPLIERS),
                "shelf_life_days": int(rng.choice([7, 30, 90, 180, 365, 730])),
                "avg_daily_sales": round(qty_this / 30, 1),
                "customer_rating": round(float(rng.uniform(2.5, 5.0)), 1),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=800, help="品目数（既定: 800）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "items.csv")
    args = parser.parse_args()

    df = generate(args.n, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"{len(df)}品目 × {len(df.columns)}項目 を {args.out} に書き出しました")


if __name__ == "__main__":
    main()
