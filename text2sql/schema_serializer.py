from text2sql.spider import Schema
def _serialize_raw_schema(schema: dict) -> str:
    """Convert a Spider database schema into consistent text."""

    db_id = schema["db_id"]
    tables = schema["table_names_original"]
    columns = schema["column_names_original"]
    types = schema["column_types"]

    # Primary key column indices
    primary_keys = set()
    for pk in schema.get("primary_keys", []):
        if isinstance(pk, int):
            primary_keys.add(pk)
        else:
            primary_keys.update(pk)

    # Foreign key mapping: source column -> target column
    foreign_keys = {
        source: target
        for source, target in schema.get("foreign_keys", [])
    }

    lines = [f"Database: {db_id}"]

    for table_idx, table_name in enumerate(tables):
        lines.append("")
        lines.append(f"Table: {table_name}")

        for col_idx, (owner_idx, col_name) in enumerate(columns):
            if owner_idx != table_idx:
                continue

            col_type = types[col_idx]
            annotations = []

            if col_idx in primary_keys:
                annotations.append("PK")

            if col_idx in foreign_keys:
                target_idx = foreign_keys[col_idx]
                target_table_idx, target_col = columns[target_idx]
                target_table = tables[target_table_idx]
                annotations.append(
                    f"FK -> {target_table}.{target_col}"
                )

            annotation_text = (
                " [" + ", ".join(annotations) + "]"
                if annotations else ""
            )

            lines.append(
                f"  - {col_name} ({col_type}){annotation_text}"
            )

    return "\n".join(lines)

def serialize_schema(schema: Schema | dict) -> str:
    """Convert a Spider schema into consistent text."""

    # Support the original dictionary format
    if isinstance(schema, dict):
        return _serialize_raw_schema(schema)

    lines = [f"Database: {schema.db_id}"]

    for table in schema.tables:
        lines.append("")
        lines.append(f"Table: {table.name}")

        for column in table.columns:
            annotations = []

            if column.is_primary_key:
                annotations.append("PK")

            for fk in schema.foreign_keys:
                if (
                    fk.table == table.name
                    and fk.column == column.name
                ):
                    annotations.append(
                        f"FK -> {fk.ref_table}.{fk.ref_column}"
                    )

            annotation_text = (
                " [" + ", ".join(annotations) + "]"
                if annotations else ""
            )

            lines.append(
                f"  - {column.name} ({column.type})"
                f"{annotation_text}"
            )

    return "\n".join(lines)