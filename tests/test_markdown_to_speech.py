
from joe.markdown_to_speech import looks_like_markdown


def test_detects_common_markdown_structures():
    samples = [
        "# Título\\n\\nParágrafo.",
        "- Primeiro item\\n- Segundo item",
        "> Citação",
        "[documentação](https://example.com)",
        "| Nome | Valor |\\n|---|---|\\n| Joe | 1 |",
        "```python\\nprint(1)```",
        "Texto **importante**.",
    ]
    assert all(looks_like_markdown(sample) for sample in samples)


def test_plain_text_is_not_misclassified_as_markdown():
    samples = [
        "Este é um texto comum sem formatação especial.",
        "O processamento em tempo real é importante.",
        "A relação custo-benefício precisa ser avaliada.",
        "Olá! Como você está hoje?",
    ]
    assert not any(looks_like_markdown(sample) for sample in samples)


def test_markdown_detection_rejects_non_string_input():
    try:
        looks_like_markdown(None)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("Era esperado TypeError")


from joe.markdown_to_speech import (
    markdown_to_speech,
    parse_markdown_ast,
    render_markdown_ast,
)


def test_parser_builds_nested_ast_for_headings_paragraphs_and_emphasis():
    nodes = parse_markdown_ast("# Título\n\nTexto **importante** e *itálico*.")

    assert [node.kind for node in nodes] == ["heading", "paragraph"]
    assert nodes[0].attributes["level"] == 1
    assert any(child.kind == "strong" for child in nodes[1].children[0].children)
    assert any(child.kind == "emphasis" for child in nodes[1].children[0].children)


def test_heading_and_paragraph_render_without_markdown_markers():
    assert markdown_to_speech("## Título\n\nTexto **em destaque**.") == (
        "Título.\n\nTexto em destaque."
    )


def test_links_read_visible_label_and_hide_url_by_default():
    assert markdown_to_speech("Consulte [a documentação](https://example.com).") == (
        "Consulte a documentação."
    )
    assert "https://example.com" in markdown_to_speech(
        "[a documentação](https://example.com)", include_link_targets=True
    )


def test_image_uses_alt_text_and_ignores_image_url():
    result = markdown_to_speech("![Diagrama da arquitetura](assets/diagram.png)")
    assert result == "Imagem: Diagrama da arquitetura."
    assert "diagram.png" not in result


def test_ordered_and_nested_lists_preserve_order():
    source = "1. Primeiro\n2. Segundo\n   - Filho A\n   - Filho B"
    result = markdown_to_speech(source)
    assert "1. Primeiro." in result
    assert "2. Segundo." in result
    assert "Subitem: Filho A." in result
    assert "Subitem: Filho B." in result


def test_task_lists_announce_completion_state():
    result = markdown_to_speech("- [x] Feito\n- [ ] A fazer")
    assert "Concluído: Feito." in result
    assert "Pendente: A fazer." in result
    assert "[x]" not in result
    assert "[ ]" not in result


def test_table_reads_each_value_with_its_column_header():
    source = "| Componente | Função |\n|---|---|\n| CPU | Processamento |\n| GPU | Paralelismo |"
    result = markdown_to_speech(source)
    assert "Componente: CPU; Função: Processamento." in result
    assert "Componente: GPU; Função: Paralelismo." in result


def test_blockquotes_are_introduced_as_quotes():
    assert markdown_to_speech("> Uma citação importante.") == (
        "Citação: Uma citação importante."
    )


def test_code_blocks_are_announced_but_not_read_by_default():
    fence = chr(96) * 3
    result = markdown_to_speech(f"{fence}python\nprint('segredo')\n{fence}")
    assert result == "Bloco de código em python omitido."
    assert "segredo" not in result


def test_code_can_be_included_explicitly():
    fence = chr(96) * 3
    result = markdown_to_speech(f"{fence}python\nprint(42)\n{fence}", include_code=True)
    assert "Código python" in result
    assert "print(42)" in result


def test_front_matter_is_omitted_from_narration():
    source = "---\ntitle: Documento\nauthor: Joe\n---\n\nConteúdo principal."
    result = markdown_to_speech(source)
    assert result == "Conteúdo principal."
    assert "author" not in result


def test_raw_html_is_not_spoken_as_markup():
    result = markdown_to_speech(
        "Texto <strong>importante</strong>.<script>alert(1)</script>"
    )
    assert "<strong>" not in result
    assert "<script>" not in result
    assert "Texto importante." in result


def test_horizontal_rules_separate_blocks_without_being_spoken():
    assert markdown_to_speech(
        "Primeiro parágrafo.\n\n---\n\nSegundo parágrafo."
    ) == "Primeiro parágrafo.\n\nSegundo parágrafo."


def test_empty_markdown_returns_empty_string():
    assert parse_markdown_ast("   \n") == ()
    assert markdown_to_speech("   \n") == ""


def test_parser_rejects_non_string_input():
    try:
        parse_markdown_ast(None)  # type: ignore[arg-type]
    except TypeError as exc:
        assert "string" in str(exc)
    else:
        raise AssertionError("Era esperado TypeError")


def test_source_is_not_mutated_and_renderer_accepts_ast():
    source = "# Original\n\nTexto."
    original = str(source)
    ast = parse_markdown_ast(source)
    assert render_markdown_ast(ast) == "Original.\n\nTexto."
    assert source == original


def test_unordered_list_without_markers_reads_items_in_order():
    assert markdown_to_speech("- Alpha\n- Beta") == "Alpha.\n\nBeta."



def test_ast_attributes_are_read_only():
    node = parse_markdown_ast("# Título")[0]
    try:
        node.attributes["level"] = 3
    except TypeError:
        pass
    else:
        raise AssertionError("Os atributos da AST devem ser imutáveis.")
