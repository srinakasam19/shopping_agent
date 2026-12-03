"""Unit tests for catalog search, ratings API, and order placement."""

import os
import tempfile
import unittest
from pathlib import Path

# Point DB_PATH to an isolated temporary SQLite file before importing src modules
_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["DB_PATH"] = str(Path(_TMP_DIR.name) / "test_store.db")

from src import reviews_api, setup_db, tools  # noqa: E402


class StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        setup_db.create_database()

    def test_search_organic_honey_filters(self) -> None:
        results = tools.search_products.invoke(
            {"keyword": "honey", "organic_only": True, "max_price": 20.0, "min_rating": 4.5}
        )
        self.assertGreaterEqual(len(results), 3)
        for item in results:
            self.assertTrue(item["is_organic"])
            self.assertLessEqual(item["price"], 20.0)
            self.assertGreaterEqual(item["average_rating"], 4.5)
            self.assertTrue(item["image_url"].startswith("assets/images/"))
            self.assertTrue(Path(item["image_url"]).exists())

    def test_search_by_description_keyword(self) -> None:
        results = tools.search_products.invoke({"keyword": "omega-3"})
        self.assertTrue(any("Flaxseed" in r["name"] or "Chia" in r["name"] for r in results))

    def test_ratings_batch_and_single(self) -> None:
        single = reviews_api.get_product_rating(1)
        batch = reviews_api.get_ratings_for_products([1, 9999])
        self.assertEqual(batch[0]["average_rating"], single["average_rating"])
        self.assertEqual(batch[1]["review_count"], 0)

    def test_place_and_list_order(self) -> None:
        res = tools.place_order.invoke({"product_id": 7})
        self.assertTrue(res["success"])
        self.assertEqual(res["order"]["product_name"], "Organic Acacia Honey")

        orders = tools.list_orders.invoke({"limit": 5})
        self.assertTrue(any(o["id"] == res["order"]["id"] for o in orders))

    def test_place_order_invalid_product(self) -> None:
        res = tools.place_order.invoke({"product_id": 99999})
        self.assertFalse(res["success"])
        self.assertIn("error", res)

    def test_catalog_categories(self) -> None:
        cats = tools.get_catalog_categories()
        self.assertEqual(sum(c["count"] for c in cats), 32)


if __name__ == "__main__":
    unittest.main()
