import sqlite3

from nbagent.cli import main


def test_generate_data_command(tmp_path):
    db = tmp_path / "cli.db"
    main(["generate-data", "--db", str(db), "--users", "150", "--seed", "1"])
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 150
