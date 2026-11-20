"""Search filters: the product predicate shared by BM25 masking and golden-label generation.

Validation against the catalog vocabulary (unknown brand/category -> suggestions) and the
Qdrant filter builder are added in phases 3-4.
"""

from __future__ import annotations

from shopsearch.models import Product, SearchFilters


def product_matches(product: Product, filters: SearchFilters) -> bool:
    if filters.brand is not None and product.brand.casefold() != filters.brand.casefold():
        return False
    if filters.category is not None and product.category.casefold() != filters.category.casefold():
        return False
    if filters.min_price is not None and product.price < filters.min_price:
        return False
    if filters.max_price is not None and product.price > filters.max_price:
        return False
    if filters.in_stock is not None and product.in_stock != filters.in_stock:
        return False
    return filters.min_rating is None or product.rating >= filters.min_rating
