"""db.init_db: additive migration of databases created by an older schema."""
from sqlalchemy import create_engine, inspect

from retail_forecast import db


def test_init_db_adds_missing_columns(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'old.db').as_posix()}")
    with eng.begin() as conn:  # v1 tables without the v2 columns
        conn.exec_driver_sql("CREATE TABLE items (store_id VARCHAR(16), item_id VARCHAR(32), "
                             "dept_id VARCHAR(32), cat_id VARCHAR(32), state_id VARCHAR(8), "
                             "PRIMARY KEY (store_id, item_id))")
        conn.exec_driver_sql("CREATE TABLE recommendations (run_date DATE, store_id VARCHAR(16), "
                             "item_id VARCHAR(32), order_qty FLOAT, "
                             "PRIMARY KEY (run_date, store_id, item_id))")
        conn.exec_driver_sql("INSERT INTO items VALUES ('CA_1', 'A', 'D', 'C', 'CA')")
    db.init_db(eng)
    db.init_db(eng)  # idempotent
    insp = inspect(eng)
    assert "segment" in {c["name"] for c in insp.get_columns("items")}
    cols = {c["name"] for c in insp.get_columns("recommendations")}
    assert {"stockout_prob", "segment", "on_hand", "stockout_flag"} <= cols
    assert insp.has_table("anomalies")
    with eng.connect() as conn:  # existing rows kept
        assert conn.exec_driver_sql("SELECT count(*) FROM items").scalar() == 1
