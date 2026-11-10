from sqlglot import parse_one, exp


def tag_sql(sql: str) -> dict:
    """Extract structural features from a SQL query."""

    tree = parse_one(sql, read="sqlite")

    # Count explicit JOIN operations
    join_count = sum(
        1 for _ in tree.find_all(exp.Join)
    )

    # Detect aggregate functions: COUNT, SUM, AVG, etc.
    has_aggregation = any(
        True for _ in tree.find_all(exp.AggFunc)
    )

    # Detect SQL clauses
    has_group_by = tree.find(exp.Group) is not None
    has_having = tree.find(exp.Having) is not None
    has_order_by = tree.find(exp.Order) is not None
    has_limit = tree.find(exp.Limit) is not None

    # Detect set operations
    set_operations = (
        exp.Union,
        exp.Intersect,
        exp.Except,
    )
    has_set_operation = any(
        isinstance(node, set_operations)
        for node in tree.walk()
    )

    # Maximum depth of SELECT statements inside SELECTs
    nesting_depth = 0

    for select in tree.find_all(exp.Select):
        depth = 0
        parent = select.parent

        while parent is not None:
            if isinstance(parent, exp.Select):
                depth += 1
            parent = parent.parent

        nesting_depth = max(nesting_depth, depth)

    return {
        "join_count": join_count,
        "has_aggregation": has_aggregation,
        "has_group_by": has_group_by,
        "has_having": has_having,
        "nesting_depth": nesting_depth,
        "has_set_operation": has_set_operation,
        "has_order_by": has_order_by,
        "has_limit": has_limit,
    }