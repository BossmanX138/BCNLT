from bosscrafts_model.raw_ast_witness import RawAstWitnessClient
from bosscrafts_model.resumable_training_semantic_audit import (
    ResumableTrainingSemanticAudit,
)


def test_decorated_scope_surface_is_verified_against_its_own_ast_node():
    source = "@Marker\nclass Example {}\nclass Other {}\n"
    queries = tuple(
        {"query_id": name, "span": [1, 0, 1, 0], "ast_relation": "class_declaration.scope",
         "scope": "module", "surface": name}
        for name in ("Example", "Other")
    )
    with RawAstWitnessClient() as client:
        result = client.inspect(source, language="java", path="Example.java", dialect=None, queries=queries)
    assert [row["scope_surface_match"] for row in result["witnesses"]] == [True, False]
    record = {"event": "SCOPE_ENTER", "span": [1, 0, 1, 0]}
    excerpt = ResumableTrainingSemanticAudit._source_excerpt(source, "Example.java", record)
    assert "class Example" in excerpt


def test_javascript_var_preserves_blocks_outside_its_function():
    source = "function outer() { if (true) { function inner() { var x = 1; } } }"
    start = source.index("x =")
    query = {
        "query_id": "x", "span": [1, start, 1, start + 1],
        "ast_relation": "variable_declarator.name",
        "scope": "module.outer.statement_block.statement_block.inner",
    }
    with RawAstWitnessClient() as client:
        result = client.inspect(source, language="javascript", path="scope.js", dialect=None, queries=(query,))
    witness = result["witnesses"][0]
    assert witness["relation_span_match"] is True
    assert witness["scope_match"] is True


def test_multiline_scope_names_use_canonical_newlines():
    from bosscrafts_model.raw_ast_witness_sidecar import _semantic_text

    assert _semantic_text("module.f(int a,\r\n int b)") == "module.f(int a,\n int b)"
    assert _semantic_text("cafe\u0301") == "caf\u00e9"
    source = "int f(int a,\r\n int b) { return a; }"
    query = {"query_id": "return", "span": [2, 10, 2, 19],
             "ast_relation": "return_statement.self", "scope": "module.f.compound_statement"}
    with RawAstWitnessClient() as client:
        result = client.inspect(source, language="c", path="scope.c", dialect=None, queries=(query,))
    assert result["witnesses"][0]["relation_span_match"] is True
    assert result["witnesses"][0]["scope_match"] is True
