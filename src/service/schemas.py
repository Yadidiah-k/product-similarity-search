from fastapi import Query
from pydantic import BaseModel

from similarity.config import get_settings

MAX_SIMILAR_PRODUCTS = get_settings().max_similar_products


class Status(BaseModel):
    status: str


def product_id_query() -> str:
    return Query(..., min_length=1, description="The product_id (uniq_id) of the product to find matches for")


def num_similar_query() -> int:
    return Query(10, ge=1, le=MAX_SIMILAR_PRODUCTS, description="How many similar products to return")
