# from text2sql.schema_serializer import serialize_schema
# from text2sql.sql_tagger import tag_sql


# def test_schema_serialization():
#     schema = {
#         "db_id": "school",
#         "table_names_original": ["student", "department"],
#         "column_names_original": [
#             [-1, "*"],
#             [0, "id"],
#             [0, "department_id"],
#             [1, "id"],
#         ],
#         "column_types": [
#             "text", "number", "number", "number"
#         ],
#         "primary_keys": [1, 3],
#         "foreign_keys": [[2, 3]],
#     }

#     result = serialize_schema(schema)

#     assert "Database: school" in result
#     assert "Table: student" in result
#     assert "id (number) [PK]" in result
#     assert "FK -> department.id" in result


# def test_aggregation_and_grouping():
#     sql = """
#         SELECT department_id, COUNT(*)
#         FROM student
#         GROUP BY department_id
#         HAVING COUNT(*) > 5
#         ORDER BY COUNT(*) DESC
#         LIMIT 3
#     """

#     tags = tag_sql(sql)

#     assert tags["has_aggregation"] is True
#     assert tags["has_group_by"] is True
#     assert tags["has_having"] is True
#     assert tags["has_order_by"] is True
#     assert tags["has_limit"] is True
#     assert tags["join_count"] == 0


# def test_join_and_nested_query():
#     sql = """
#         SELECT s.name
#         FROM student AS s
#         JOIN department AS d ON s.department_id = d.id
#         WHERE s.id IN (
#             SELECT student_id FROM enrollment
#         )
#     """

#     tags = tag_sql(sql)

#     assert tags["join_count"] == 1
#     assert tags["nesting_depth"] == 1


# def test_set_operation():
#     sql = "SELECT id FROM a UNION SELECT id FROM b"

#     tags = tag_sql(sql)

#     assert tags["has_set_operation"] is True
#     assert tags["nesting_depth"] == 0



# import json

# with open("data/processed/dev_tagged.jsonl") as f:
#     records = [json.loads(line) for line in f]

# for record in records[:30]:
#     print("Question:", record["question"])
#     print("SQL:", record["gold_sql"])
#     print("Tags:", record["structure_tags"])
#     print()


import json
from collections import defaultdict

with open("data/processed/dev_tagged.jsonl") as f:
    records = [json.loads(line) for line in f]

groups = defaultdict(list)

for record in records:
    tags = record["structure_tags"]

    if tags is None:
        continue

    if tags["join_count"] > 0:
        groups["JOIN"].append(record)
    if tags["has_aggregation"]:
        groups["Aggregation"].append(record)
    if tags["has_group_by"] or tags["has_having"]:
        groups["GROUP BY / HAVING"].append(record)
    if tags["nesting_depth"] > 0:
        groups["Nested Query"].append(record)
    if tags["has_set_operation"]:
        groups["Set Operations"].append(record)
    if tags["has_order_by"] or tags["has_limit"]:
        groups["ORDER BY / LIMIT"].append(record)

for category, examples in groups.items():
    print(f"\n===== {category} ({len(examples)}) =====")
    for record in examples[:3]:
        print("SQL:", record["gold_sql"])
        print("Tags:", record["structure_tags"])
        print()