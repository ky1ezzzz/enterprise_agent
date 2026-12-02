"""Unit tests for SQLValidator security & LIMIT governance."""

from __future__ import annotations

import unittest

from app.sql.validator import SQLValidator


class TestSQLValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.validator = SQLValidator(max_rows=200)

    def test_valid_select_injects_limit(self) -> None:
        res = self.validator.validate(
            "SELECT dept_id, SUM(pay_amount) FROM dwd_orders WHERE is_deleted = 0 GROUP BY dept_id"
        )
        self.assertTrue(res.ok, res.error)
        self.assertIn("LIMIT 200", res.normalized_sql.upper())

    def test_caps_excessive_limit(self) -> None:
        res = self.validator.validate("SELECT order_id FROM dwd_orders LIMIT 5000")
        self.assertTrue(res.ok, res.error)
        self.assertIn("LIMIT 200", res.normalized_sql.upper())
        self.assertNotIn("5000", res.normalized_sql)

    def test_blocks_dml_and_ddl(self) -> None:
        for bad_sql in (
            "DELETE FROM dwd_orders WHERE order_id = 1",
            "UPDATE dwd_orders SET pay_amount = 0",
            "DROP TABLE dwd_orders",
            "INSERT INTO dwd_orders VALUES (1)",
        ):
            res = self.validator.validate(bad_sql)
            self.assertFalse(res.ok, f"Should block: {bad_sql}")

    def test_blocks_multi_statement_injection(self) -> None:
        res = self.validator.validate("SELECT * FROM dwd_orders; DROP TABLE dwd_orders;")
        self.assertFalse(res.ok)

    def test_blocks_outfile_and_sleep(self) -> None:
        self.assertFalse(
            self.validator.validate("SELECT * FROM dwd_orders INTO OUTFILE '/tmp/x.csv'").ok
        )
        self.assertFalse(
            self.validator.validate("SELECT SLEEP(10) FROM dwd_orders").ok
        )

    def test_strips_markdown_fence_and_comments(self) -> None:
        raw = "```sql\n-- comment\nSELECT order_id FROM dwd_orders /* inline */\n```"
        res = self.validator.validate(raw)
        self.assertTrue(res.ok, res.error)
        self.assertNotIn("-- comment", res.normalized_sql)
        self.assertNotIn("/* inline */", res.normalized_sql)


if __name__ == "__main__":
    unittest.main()
