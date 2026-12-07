import sqlite3

import pandas as pd
import pytest

from ai_data_analyst.connectors import Catalog, ConnectorError
from tests.conftest import SALES_CSV


def test_load_csv_and_tables(catalog):
    assert catalog.tables() == ["sales"]
    assert catalog.table("sales").shape[0] == 240


def test_profile_row_count_and_columns(catalog):
    profiles = catalog.profile()
    assert len(profiles) == 1
    profile = profiles[0]
    assert profile.rows == 240
    assert "revenue" in profile.column_names()
    assert "region" in profile.column_names()
    revenue = next(c for c in profile.columns if c.name == "revenue")
    assert revenue.null_count == 0
    assert revenue.distinct_count == 59


def test_schema(catalog):
    schema = catalog.schema()
    assert set(schema["sales"]) == {
        "order_id", "date", "region", "product", "category",
        "channel", "units", "unit_price", "revenue",
    }


def test_table_returns_copy(catalog):
    df = catalog.table("sales")
    df.loc[0, "revenue"] = -1
    assert catalog.table("sales").iloc[0]["revenue"] != -1


def test_sql_select(catalog):
    df = catalog.sql("SELECT region, SUM(revenue) AS total FROM sales GROUP BY region")
    assert len(df) == 4
    assert abs(df["total"].sum() - 157009.42) < 0.01


def test_sql_with_prefix_allowed(catalog):
    df = catalog.sql("WITH x AS (SELECT * FROM sales) SELECT COUNT(*) AS n FROM x")
    assert int(df.iloc[0]["n"]) == 240


def test_sql_forbids_delete():
    cat = Catalog()
    cat.load_csv(SALES_CSV)
    with pytest.raises(ConnectorError):
        cat.sql("DELETE FROM sales")
    cat.close()


def test_sql_forbids_non_select():
    cat = Catalog()
    cat.load_csv(SALES_CSV)
    with pytest.raises(ConnectorError):
        cat.sql("UPDATE sales SET revenue = 0")
    cat.close()


def test_sql_forbids_multiple_statements():
    cat = Catalog()
    cat.load_csv(SALES_CSV)
    with pytest.raises(ConnectorError):
        cat.sql("SELECT * FROM sales; SELECT * FROM sales")
    cat.close()


def test_sql_auto_limit():
    cat = Catalog(max_rows=5)
    cat.load_csv(SALES_CSV)
    df = cat.sql("SELECT * FROM sales")
    assert len(df) == 5
    cat.close()


def test_sql_explicit_limit_kept():
    cat = Catalog(max_rows=1000)
    cat.load_csv(SALES_CSV)
    df = cat.sql("SELECT * FROM sales LIMIT 3")
    assert len(df) == 3
    cat.close()


def test_load_missing_csv_raises():
    cat = Catalog()
    with pytest.raises(ConnectorError):
        cat.load_csv("/tmp/does-not-exist-xyz.csv")
    cat.close()


def test_duplicate_table_raises(catalog):
    with pytest.raises(ConnectorError):
        catalog.load_csv(SALES_CSV)


def test_unknown_table_raises(catalog):
    with pytest.raises(ConnectorError):
        catalog.table("nope")


def test_load_sqlite(tmp_path):
    db_path = tmp_path / "store.db"
    df = pd.read_csv(SALES_CSV)
    conn = sqlite3.connect(db_path)
    df.to_sql("orders", conn, index=False)
    conn.close()
    cat = Catalog()
    loaded = cat.load_sqlite(db_path)
    assert loaded == ["orders"]
    assert cat.table("orders").shape[0] == 240
    cat.close()


def test_load_missing_sqlite_raises():
    cat = Catalog()
    with pytest.raises(ConnectorError):
        cat.load_sqlite("/tmp/does-not-exist-xyz.db")
    cat.close()


def test_load_dataframe():
    cat = Catalog()
    cat.load_dataframe("tiny", pd.DataFrame({"a": [1, 2, 3]}))
    assert cat.tables() == ["tiny"]
    assert cat.profile()[0].rows == 3
    cat.close()
