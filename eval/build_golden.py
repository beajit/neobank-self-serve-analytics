"""Source of truth for the golden set. Run `python eval/build_golden.py` to regenerate
eval/golden_set.jsonl. Every reference query is reviewed by hand; keep them minimal (only the
columns the question asks for) because the evaluator tolerates extra predicted columns but not
missing ones."""

import json
from pathlib import Path

PAID_ON = "start_date <= '{d}' AND (end_date IS NULL OR end_date > '{d}')"
PB_CTE = """WITH monthly AS (
  SELECT user_id, strftime('%Y-%m-01', txn_date) AS month,
         SUM(CASE WHEN txn_type = 'direct_deposit' AND amount_eur >= 500 THEN 1 ELSE 0 END) AS sal,
         SUM(CASE WHEN txn_type = 'recurring_payment' THEN 1 ELSE 0 END) AS rec
  FROM transactions GROUP BY user_id, month),
pb AS (SELECT user_id FROM monthly WHERE month = '2026-06-01' AND sal >= 1 AND rec >= 2)"""

CASES = [
    (
        "acq_total",
        "How many users have signed up in total?",
        "SELECT COUNT(*) AS users FROM users",
        ["acquisition", "easy"],
    ),
    (
        "acq_by_channel",
        "How many users signed up through each acquisition channel?",
        "SELECT acquisition_channel, COUNT(*) AS users FROM users GROUP BY acquisition_channel",
        ["acquisition", "easy"],
    ),
    (
        "mau_jun",
        "What was MAU in June 2026?",
        "SELECT COUNT(DISTINCT user_id) AS mau FROM monthly_activity "
        "WHERE activity_month = '2026-06-01'",
        ["engagement", "mau", "easy"],
    ),
    (
        "mau_trend_2026",
        "Show monthly active users for each month of 2026.",
        "SELECT activity_month, COUNT(DISTINCT user_id) AS mau FROM monthly_activity "
        "WHERE activity_month >= '2026-01-01' GROUP BY activity_month ORDER BY activity_month",
        ["engagement", "mau", "easy"],
    ),
    (
        "sessions_by_os",
        "What was the average number of sessions per active user in June 2026, "
        "split by device OS?",
        "SELECT u.device_os, ROUND(AVG(a.sessions), 2) AS avg_sessions FROM monthly_activity a "
        "JOIN users u ON u.user_id = a.user_id WHERE a.activity_month = '2026-06-01' "
        "GROUP BY u.device_os",
        ["engagement", "medium"],
    ),
    (
        "m3_retention_jan26",
        "What was month-3 retention for the January 2026 signup cohort?",
        "SELECT ROUND(1.0 * COUNT(DISTINCT a.user_id) / (SELECT COUNT(*) FROM users "
        "WHERE signup_date BETWEEN '2026-01-01' AND '2026-01-31'), 4) AS m3_retention "
        "FROM monthly_activity a JOIN users u ON u.user_id = a.user_id "
        "WHERE u.signup_date BETWEEN '2026-01-01' AND '2026-01-31' "
        "AND a.activity_month = '2026-04-01'",
        ["engagement", "cohort_retention", "hard"],
    ),
    (
        "pb_users_jun",
        "How many primary bank users did we have in June 2026?",
        PB_CTE + " SELECT COUNT(*) AS primary_bank_users FROM pb",
        ["primary_banking", "primary_bank_users", "medium"],
    ),
    (
        "pb_rate_jun",
        "What was the primary bank rate in June 2026?",
        PB_CTE + " SELECT ROUND(1.0 * (SELECT COUNT(*) FROM pb) / (SELECT COUNT(DISTINCT user_id) "
        "FROM monthly_activity WHERE activity_month = '2026-06-01'), 4) AS primary_bank_rate",
        ["primary_banking", "primary_bank_rate", "medium"],
    ),
    (
        "pb_top_country",
        "Which country had the highest primary bank rate in June 2026?",
        PB_CTE
        + """, mau AS (SELECT a.user_id, u.country FROM monthly_activity a
       JOIN users u ON u.user_id = a.user_id WHERE a.activity_month = '2026-06-01')
     SELECT mau.country FROM mau LEFT JOIN pb ON pb.user_id = mau.user_id
     GROUP BY mau.country ORDER BY 1.0 * COUNT(pb.user_id) / COUNT(*) DESC LIMIT 1""",
        ["primary_banking", "primary_bank_rate", "hard"],
    ),
    (
        "salary_jun",
        "How many users received a salary deposit (direct deposit of at least "
        "500 EUR) in June 2026?",
        "SELECT COUNT(DISTINCT user_id) AS users FROM transactions "
        "WHERE txn_type = 'direct_deposit' "
        "AND amount_eur >= 500 AND txn_date BETWEEN '2026-06-01' AND '2026-06-30'",
        ["primary_banking", "easy"],
    ),
    (
        "card_spend_jun",
        "What was total card spend in June 2026?",
        "SELECT ROUND(SUM(amount_eur), 2) AS card_spend_eur FROM transactions "
        "WHERE txn_type = 'card_payment' AND txn_date BETWEEN '2026-06-01' AND '2026-06-30'",
        ["engagement", "easy"],
    ),
    (
        "top_merchant_2026",
        "Which merchant category had the highest card spend in 2026?",
        "SELECT merchant_category FROM transactions WHERE txn_type = 'card_payment' "
        "AND txn_date >= '2026-01-01' GROUP BY merchant_category ORDER BY SUM(amount_eur) DESC "
        "LIMIT 1",
        ["engagement", "medium"],
    ),
    (
        "paid_subs_jun",
        "How many paid subscribers did we have at the end of June 2026?",
        "SELECT COUNT(DISTINCT user_id) AS paid_subscribers FROM subscriptions WHERE "
        + PAID_ON.format(d="2026-06-30"),
        ["subscriptions", "paid_subscribers", "easy"],
    ),
    (
        "mrr_jun",
        "What was MRR at the end of June 2026?",
        "SELECT ROUND(SUM(monthly_price_eur), 2) AS mrr_eur FROM subscriptions WHERE "
        + PAID_ON.format(d="2026-06-30"),
        ["subscriptions", "mrr", "easy"],
    ),
    (
        "mrr_by_plan",
        "Break down MRR by plan at the end of June 2026.",
        "SELECT plan, ROUND(SUM(monthly_price_eur), 2) AS mrr_eur FROM subscriptions WHERE "
        + PAID_ON.format(d="2026-06-30")
        + " GROUP BY plan",
        ["subscriptions", "mrr", "medium"],
    ),
    (
        "arppu_jun",
        "What was ARPPU at the end of June 2026?",
        "SELECT ROUND(SUM(monthly_price_eur) / COUNT(DISTINCT user_id), 2) AS arppu_eur "
        "FROM subscriptions WHERE " + PAID_ON.format(d="2026-06-30"),
        ["subscriptions", "arppu", "medium"],
    ),
    (
        "paid_by_country",
        "How many paid subscribers did each country have at the end of June 2026?",
        "SELECT u.country, COUNT(DISTINCT s.user_id) AS paid_subscribers FROM subscriptions s "
        "JOIN users u ON u.user_id = s.user_id WHERE s.start_date <= '2026-06-30' "
        "AND (s.end_date IS NULL OR s.end_date > '2026-06-30') GROUP BY u.country",
        ["subscriptions", "paid_subscribers", "medium"],
    ),
    (
        "churn_may",
        "What was the paid-plan churn rate in May 2026?",
        """WITH s0 AS (SELECT DISTINCT user_id FROM subscriptions WHERE """
        + PAID_ON.format(d="2026-05-01")
        + """),
     s1 AS (SELECT DISTINCT user_id FROM subscriptions WHERE """
        + PAID_ON.format(d="2026-05-31")
        + """)
     SELECT ROUND(1.0 * SUM(CASE WHEN s1.user_id IS NULL THEN 1 ELSE 0 END) / COUNT(*), 4)
       AS churn_rate FROM s0 LEFT JOIN s1 ON s1.user_id = s0.user_id""",
        ["subscriptions", "subscription_churn_rate", "hard"],
    ),
    (
        "tier_upgrades_2026",
        "How many tier upgrades happened in 2026?",
        "SELECT COUNT(*) AS tier_upgrades FROM subscriptions WHERE end_reason = 'upgrade' "
        "AND end_date >= '2026-01-01'",
        ["subscriptions", "tier_upgrades", "easy"],
    ),
    (
        "new_paid_2026",
        "How many users converted from free to paid in each month of 2026?",
        "WITH f AS (SELECT user_id, MIN(start_date) AS first_start FROM subscriptions "
        "GROUP BY user_id) SELECT strftime('%Y-%m-01', first_start) AS month, COUNT(*) AS "
        "new_paid_users FROM f WHERE first_start >= '2026-01-01' GROUP BY month ORDER BY month",
        ["subscriptions", "new_paid_conversions", "medium"],
    ),
    (
        "referral_paid_share",
        "What share of users acquired through referral were paid "
        "subscribers at the end of June 2026?",
        "SELECT ROUND(1.0 * COUNT(DISTINCT s.user_id) / (SELECT COUNT(*) FROM users "
        "WHERE acquisition_channel = 'referral'), 4) AS paid_share FROM subscriptions s "
        "JOIN users u ON u.user_id = s.user_id WHERE u.acquisition_channel = 'referral' AND "
        "s.start_date <= '2026-06-30' AND (s.end_date IS NULL OR s.end_date > '2026-06-30')",
        ["subscriptions", "acquisition", "hard"],
    ),
    (
        "paid_pb_share",
        "What share of paid subscribers at the end of June 2026 were primary "
        "bank users in June 2026?",
        PB_CTE
        + """, paid AS (SELECT DISTINCT user_id FROM subscriptions WHERE """
        + PAID_ON.format(d="2026-06-30")
        + """)
     SELECT ROUND(1.0 * COUNT(pb.user_id) / COUNT(*), 4) AS share_primary_bank
     FROM paid LEFT JOIN pb ON pb.user_id = paid.user_id""",
        ["subscriptions", "primary_banking", "hard"],
    ),
]

if __name__ == "__main__":
    out = Path(__file__).parent / "golden_set.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for cid, q, sql, tags in CASES:
            f.write(
                json.dumps(
                    {"id": cid, "question": q, "reference_sql": " ".join(sql.split()), "tags": tags}
                )
                + "\n"
            )
    print(f"Wrote {len(CASES)} cases to {out}")
