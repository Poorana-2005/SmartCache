import time

from app import config, db
from app.cache import is_time_sensitive


def test_time_sensitive_rule():
    assert is_time_sensitive("What is the weather today?")
    assert is_time_sensitive("latest news")
    assert not is_time_sensitive("What is machine learning?")


def test_expired_entries_are_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "t.db"))
    db.init_db()
    now = time.time()
    old = db.insert_entry("q1", b"x", "a", "m", "v1", "default", now - 10, now - 1)
    new = db.insert_entry("q2", b"x", "a", "m", "v1", "default", now, now + 100)
    assert db.delete_expired() == [old]
    assert db.get_entry(new) is not None


def test_stats_hit_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "t.db"))
    db.init_db()
    db.log_request("a", "hit", 0.9, 1, 10.0, False)
    db.log_request("b", "miss", 0.2, 2, 1000.0, True)
    assert db.stats()["hit_rate"] == 0.5
