import pytest

from nbagent.sql_guard import UnsafeSQLError, validate_sql

ALLOWED = {"users", "transactions", "subscriptions", "monthly_activity"}


def test_simple_select_gets_limit():
    assert validate_sql("SELECT * FROM users", ALLOWED, 100).endswith("LIMIT 100")


def test_existing_limit_preserved():
    assert "LIMIT 5" in validate_sql("SELECT user_id FROM users LIMIT 5", ALLOWED)


def test_cte_and_join_allowed():
    sql = (
        "WITH paid AS (SELECT user_id FROM subscriptions) "
        "SELECT u.country, COUNT(*) FROM users u JOIN paid p ON p.user_id = u.user_id "
        "GROUP BY 1"
    )
    assert "paid" in validate_sql(sql, ALLOWED)


def test_union_allowed():
    validate_sql("SELECT user_id FROM users UNION SELECT user_id FROM subscriptions", ALLOWED)


def test_trailing_semicolon_ok():
    validate_sql("SELECT 1 FROM users;", ALLOWED)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE users",
        "DELETE FROM users",
        "UPDATE users SET country = 'DE'",
        "INSERT INTO users (user_id) VALUES (1)",
        "CREATE TABLE x (a int)",
        "PRAGMA table_info(users)",
        "ATTACH DATABASE 'x.db' AS x",
        "SELECT * FROM users; DROP TABLE users",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM main.users",
        "SELECT * FROM secret_salaries",
        "",
        "this is not sql at all (",
    ],
)
def test_unsafe_sql_rejected(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql, ALLOWED)
