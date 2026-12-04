"""BRBP: provably optimal Boolean rule sets by branch-and-price.

Generator pricing, column generation and branch-and-price for rule sets, with the itemset tools
they build on: an item language over a data frame, covers and closures of itemsets, the
chi-square tie-break and loaders for the benchmark datasets. Pricing over parameterized literals
calls the Java constraint DNFCover through a pricing server (module hybrid).
"""

from .items import complement_index, item_matrix, item_name, make_items
from .itemsets import closure, cover, is_generator, rule_matrix
from .measures import chi2

__version__ = "0.1.0"

__all__ = [
    "chi2", "closure", "complement_index", "cover", "is_generator", "item_matrix", "item_name", "make_items",
    "rule_matrix",
]
