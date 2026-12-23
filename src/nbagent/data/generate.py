"""Synthetic neobank data generator.

Produces a SQLite database with four tables (users, monthly_activity, transactions,
subscriptions) covering Jan 2025 - Jun 2026. The data is fully synthetic, but it is
generated from a simple behavioural model so that the relationships an analyst would
expect actually exist in the data:

* Each user has a latent engagement score, shifted by acquisition channel quality.
* Highly engaged users are more likely to move their salary over ("primary bank" users).
* Primary bank users make more recurring payments, are more likely to buy a paid plan
  and churn less from paid plans.
* Paid users have more app sessions.

No real customer data is used anywhere.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
END = pd.Timestamp("2026-06-30")
LAST_SIGNUP = pd.Timestamp("2026-05-31")

COUNTRIES = {"DE": 0.34, "FR": 0.18, "ES": 0.14, "IT": 0.14, "AT": 0.08, "NL": 0.07, "PT": 0.05}
SALARY_MEDIAN_EUR = {
    "DE": 2900,
    "FR": 2600,
    "ES": 2000,
    "IT": 2100,
    "AT": 2800,
    "NL": 3000,
    "PT": 1500,
}
CHANNELS = {
    "organic": 0.30,
    "paid_social": 0.25,
    "referral": 0.20,
    "app_store_search": 0.15,
    "partnership": 0.10,
}
CHANNEL_QUALITY = {
    "organic": 0.2,
    "paid_social": -0.4,
    "referral": 0.5,
    "app_store_search": 0.0,
    "partnership": 0.1,
}
AGE_BANDS = {"18-24": 0.22, "25-34": 0.38, "35-44": 0.22, "45-54": 0.12, "55+": 0.06}
PLANS = {"plus": 4.90, "premium": 9.90, "metal": 16.90}
PLAN_ORDER = ["plus", "premium", "metal"]
MERCHANT_CATEGORIES = [
    "groceries",
    "restaurants",
    "transport",
    "shopping",
    "travel",
    "entertainment",
    "health",
    "utilities",
]

DDL = """
CREATE TABLE users (
    user_id             INTEGER PRIMARY KEY,
    signup_date         TEXT NOT NULL,      -- YYYY-MM-DD
    country             TEXT NOT NULL,      -- ISO-2 country code
    acquisition_channel TEXT NOT NULL,
    device_os           TEXT NOT NULL,      -- ios | android
    age_band            TEXT NOT NULL
);

CREATE TABLE monthly_activity (
    user_id         INTEGER NOT NULL REFERENCES users(user_id),
    activity_month  TEXT NOT NULL,          -- first day of month, YYYY-MM-01
    sessions        INTEGER NOT NULL,
    active_days     INTEGER NOT NULL,
    PRIMARY KEY (user_id, activity_month)
);

CREATE TABLE transactions (
    transaction_id    INTEGER PRIMARY KEY,
    user_id           INTEGER NOT NULL REFERENCES users(user_id),
    txn_date          TEXT NOT NULL,        -- YYYY-MM-DD
    txn_type          TEXT NOT NULL,        -- direct_deposit | recurring_payment | card_payment
                                            -- | transfer_in | transfer_out | atm_withdrawal
    direction         TEXT NOT NULL,        -- in | out
    amount_eur        REAL NOT NULL,        -- always positive
    merchant_category TEXT                  -- only for card_payment
);

CREATE TABLE subscriptions (
    subscription_id   INTEGER PRIMARY KEY,
    user_id           INTEGER NOT NULL REFERENCES users(user_id),
    plan              TEXT NOT NULL,        -- plus | premium | metal (no row = free standard)
    monthly_price_eur REAL NOT NULL,
    start_date        TEXT NOT NULL,
    end_date          TEXT,                 -- NULL while active
    end_reason        TEXT                  -- upgrade | downgrade | cancelled | NULL
);

CREATE INDEX idx_activity_month ON monthly_activity(activity_month);
CREATE INDEX idx_txn_user_date ON transactions(user_id, txn_date);
CREATE INDEX idx_txn_type_date ON transactions(txn_type, txn_date);
CREATE INDEX idx_sub_user ON subscriptions(user_id);
"""


def _choice(rng: np.random.Generator, dist: dict[str, float], n: int) -> np.ndarray:
    keys = list(dist)
    p = np.array(list(dist.values()), dtype=float)
    return rng.choice(keys, size=n, p=p / p.sum())


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def _random_dates_in_month(
    rng: np.random.Generator, month_start: pd.Series, floor: pd.Series | None = None
) -> pd.Series:
    """Uniform random date within each month, never after END and never before `floor`."""
    month_start = pd.to_datetime(month_start)
    days_in_month = month_start.dt.days_in_month.to_numpy()
    offsets = np.floor(rng.random(len(month_start)) * days_in_month).astype(int)
    dates = month_start + pd.to_timedelta(offsets, unit="D")
    if floor is not None:
        dates = dates.where(dates >= floor, floor)
    return dates.where(dates <= END, END)


def generate(n_users: int = 4000, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Generate all tables as DataFrames (deterministic for a given seed)."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(START, END, freq="MS")
    n_months = len(months)

    # ---- users --------------------------------------------------------------------------
    signup = START + pd.to_timedelta(
        rng.integers(0, (LAST_SIGNUP - START).days + 1, n_users), unit="D"
    )
    users = pd.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1),
            "signup_date": signup,
            "country": _choice(rng, COUNTRIES, n_users),
            "acquisition_channel": _choice(rng, CHANNELS, n_users),
            "device_os": rng.choice(["ios", "android"], size=n_users, p=[0.55, 0.45]),
            "age_band": _choice(rng, AGE_BANDS, n_users),
        }
    )

    # latent traits (never written to the database)
    engagement = rng.normal(0, 1, n_users) + users["acquisition_channel"].map(CHANNEL_QUALITY)
    engagement = engagement.to_numpy()
    becomes_primary = rng.random(n_users) < _sigmoid(-1.0 + 1.1 * engagement)
    primary_lag = rng.geometric(0.35, n_users) - 1  # months after signup
    lifetime = rng.geometric(0.02 + 0.08 * _sigmoid(-1.5 * engagement), n_users)  # months active
    salary_level = users["country"].map(SALARY_MEDIAN_EUR).to_numpy() * rng.lognormal(
        0, 0.25, n_users
    )
    core_age = users["age_band"].isin(["25-34", "35-44"]).to_numpy()

    signup_month_idx = ((signup.year - START.year) * 12 + signup.month - START.month).to_numpy()

    # ---- user-month grid ------------------------------------------------------------------
    n_avail = n_months - signup_month_idx
    grid = pd.DataFrame({"u": np.repeat(np.arange(n_users), n_avail)})
    grid["offset"] = grid.groupby("u").cumcount()
    grid["month_idx"] = signup_month_idx[grid["u"]] + grid["offset"]
    grid["month"] = months[grid["month_idx"].to_numpy()]
    u = grid["u"].to_numpy()
    grid["within_life"] = grid["offset"].to_numpy() < lifetime[u]
    grid["active"] = grid["within_life"] & (rng.random(len(grid)) > 0.08)
    grid["primary"] = (
        becomes_primary[u] & (grid["offset"].to_numpy() >= primary_lag[u]) & grid["within_life"]
    )

    # ---- subscriptions (stateful, so a per-user loop) ------------------------------------
    sub_rows: list[dict] = []
    paid_flag = np.zeros(len(grid), dtype=bool)
    grid_pos = 0
    for ui in range(n_users):
        k = int(n_avail[ui])
        plan: str | None = None
        start: pd.Timestamp | None = None
        signup_date = signup[ui]
        for j in range(k):
            row = grid_pos + j
            active = bool(grid.at[row, "active"])
            primary = bool(grid.at[row, "primary"])
            month_start = months[signup_month_idx[ui] + j]
            day = month_start + pd.Timedelta(days=int(rng.integers(0, month_start.days_in_month)))
            day = min(max(day, signup_date), END)
            if plan is None:
                p_buy = _sigmoid(-4.3 + 0.6 * engagement[ui] + 1.0 * primary + 0.3 * core_age[ui])
                if active and rng.random() < p_buy:
                    plan = str(rng.choice(PLAN_ORDER, p=[0.50, 0.38, 0.12]))
                    start = day
            else:
                p_churn = (
                    0.03
                    + (0.12 if not active else 0.0)
                    + (0.02 if engagement[ui] < -0.5 else 0.0)
                    - (0.012 if primary else 0.0)
                )
                p_up = 0.015 if (active and plan != "metal") else 0.0
                p_down = 0.006 if plan != "plus" else 0.0
                r = rng.random()
                event = None
                if r < p_churn:
                    event = "cancelled"
                elif r < p_churn + p_up:
                    event = "upgrade"
                elif r < p_churn + p_up + p_down:
                    event = "downgrade"
                if event is not None and day > start:
                    sub_rows.append(
                        {
                            "user_id": ui + 1,
                            "plan": plan,
                            "monthly_price_eur": PLANS[plan],
                            "start_date": start,
                            "end_date": day,
                            "end_reason": event,
                        }
                    )
                    if event == "cancelled":
                        plan, start = None, None
                    else:
                        step = 1 if event == "upgrade" else -1
                        plan = PLAN_ORDER[PLAN_ORDER.index(plan) + step]
                        start = day
            paid_flag[row] = plan is not None
        if plan is not None:
            sub_rows.append(
                {
                    "user_id": ui + 1,
                    "plan": plan,
                    "monthly_price_eur": PLANS[plan],
                    "start_date": start,
                    "end_date": pd.NaT,
                    "end_reason": None,
                }
            )
        grid_pos += k
    grid["paid"] = paid_flag

    subscriptions = pd.DataFrame(sub_rows).sort_values(["start_date", "user_id"])
    subscriptions.insert(0, "subscription_id", np.arange(1, len(subscriptions) + 1))

    # ---- monthly activity -------------------------------------------------------------
    act = grid[grid["active"]].copy()
    ua = act["u"].to_numpy()
    lam = np.exp(
        2.2
        + 0.45 * engagement[ua]
        + 0.35 * act["primary"].to_numpy()
        + 0.25 * act["paid"].to_numpy()
    )
    act["sessions"] = np.maximum(1, rng.poisson(lam))
    p_day = 1 - np.exp(-act["sessions"].to_numpy() / 12)
    act["active_days"] = np.clip(rng.binomial(30, p_day), 1, None)
    act["active_days"] = np.minimum(act["active_days"], act["sessions"])
    monthly_activity = pd.DataFrame(
        {
            "user_id": ua + 1,
            "activity_month": act["month"].dt.strftime("%Y-%m-%d").to_numpy(),
            "sessions": act["sessions"].to_numpy(),
            "active_days": act["active_days"].to_numpy(),
        }
    )

    # ---- transactions ---------------------------------------------------------------
    is_primary = act["primary"].to_numpy()
    signup_floor = signup[ua]
    parts: list[pd.DataFrame] = []

    def emit(counts: np.ndarray, txn_type: str, direction: str, amount_fn, category: bool = False):
        idx = np.repeat(np.arange(len(act)), counts)
        if len(idx) == 0:
            return
        dates = _random_dates_in_month(
            rng, pd.Series(act["month"].to_numpy()[idx]), pd.Series(signup_floor[idx])
        )
        parts.append(
            pd.DataFrame(
                {
                    "user_id": ua[idx] + 1,
                    "txn_date": dates.dt.strftime("%Y-%m-%d").to_numpy(),
                    "txn_type": txn_type,
                    "direction": direction,
                    "amount_eur": np.round(amount_fn(idx), 2),
                    "merchant_category": (
                        rng.choice(MERCHANT_CATEGORIES, size=len(idx)) if category else None
                    ),
                }
            )
        )

    # salary deposits for primary-bank users, small benefit deposits for a few others
    emit(
        (is_primary & (rng.random(len(act)) < 0.93)).astype(int),
        "direct_deposit",
        "in",
        lambda i: salary_level[ua[i]] * rng.normal(1, 0.03, len(i)),
    )
    emit(
        (~is_primary & (rng.random(len(act)) < 0.05)).astype(int),
        "direct_deposit",
        "in",
        lambda i: rng.uniform(150, 480, len(i)),
    )
    emit(
        rng.poisson(np.where(is_primary, 2.8, 0.7)),
        "recurring_payment",
        "out",
        lambda i: rng.lognormal(3.8, 0.8, len(i)),
    )
    emit(
        rng.poisson(np.minimum(act["sessions"].to_numpy() * 0.7, 40)),
        "card_payment",
        "out",
        lambda i: rng.lognormal(3.0, 0.9, len(i)),
        category=True,
    )
    emit(
        rng.poisson(np.where(is_primary, 0.6, 1.3)),
        "transfer_in",
        "in",
        lambda i: rng.lognormal(5.0, 1.0, len(i)),
    )
    emit(
        rng.poisson(1.0, len(act)), "transfer_out", "out", lambda i: rng.lognormal(4.8, 1.0, len(i))
    )
    emit(
        rng.poisson(0.6, len(act)),
        "atm_withdrawal",
        "out",
        lambda i: rng.choice([20.0, 50.0, 100.0, 200.0], size=len(i)),
    )

    transactions = pd.concat(parts, ignore_index=True).sort_values(["txn_date", "user_id"])
    transactions.insert(0, "transaction_id", np.arange(1, len(transactions) + 1))

    users["signup_date"] = users["signup_date"].dt.strftime("%Y-%m-%d")
    for col in ("start_date", "end_date"):
        subscriptions[col] = pd.to_datetime(subscriptions[col]).dt.strftime("%Y-%m-%d")
    end = subscriptions["end_date"].astype(object)
    subscriptions["end_date"] = end.where(end.notna(), None)
    reason = subscriptions["end_reason"].astype(object)
    subscriptions["end_reason"] = reason.where(reason.notna(), None)

    return {
        "users": users,
        "monthly_activity": monthly_activity,
        "transactions": transactions.reset_index(drop=True),
        "subscriptions": subscriptions.reset_index(drop=True),
    }


def write_sqlite(tables: dict[str, pd.DataFrame], db_path: str | Path) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    with sqlite3.connect(db_path) as conn:
        conn.executescript(DDL)
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="append", index=False)
        conn.commit()
    return db_path


def build_database(
    db_path: str | Path = "data/neobank.db", n_users: int = 4000, seed: int = 7
) -> Path:
    return write_sqlite(generate(n_users=n_users, seed=seed), db_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic neobank database")
    parser.add_argument("--db", default="data/neobank.db")
    parser.add_argument("--users", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    path = build_database(args.db, args.users, args.seed)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
