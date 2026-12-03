from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Mapping
from types import MappingProxyType

from markdown_it import MarkdownIt


@dataclass(frozen=True, slots=True)
class MarkdownNode:
    """Nó imutável da AST usada para interpretar documentos Markdown."""

    kind: str
    text: str = ""
    attributes: Mapping[str, object] = field(default_factory=dict)
    children: tuple[MarkdownNode, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))
        object.__setattr__(self, "children", tuple(self.children))


@dataclass(slots=True)
class _MutableNode:
    kind: str
    text: str = ""
    attributes: dict[str, object] = field(default_factory=dict)
    children: list[_MutableNode] = field(default_factory=list)


_FRONT_MATTER = re.compile(
    r"\A---[ \t]*\r?\n.*?\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)",
    flags=re.DOTALL,
)
_TASK_MARKER = re.compile(r"^\s*\[([ xX])\]\s*")
_HTML_INPUT = re.compile(r"<input\b[^>]*type\s*=\s*['\"]?checkbox['\"]?[^>]*>", re.I)
_HTML_CHECKED = re.compile(r"\bchecked(?:\s|=|>)", re.I)
_HTML_BREAK = re.compile(r"<br\s*/?>", re.I)


def _copy_attrs(token: object) -> dict[str, object]:
    attrs = getattr(token, "attrs", None) or {}
    if isinstance(attrs, dict):
        return dict(attrs)
    try:
        return dict(attrs)
    except (TypeError, ValueError):
        return {}


def _block_kind(token_type: str) -> str:
    name = token_type.removesuffix("_open")
    return {
        "bullet_list": "list",
        "ordered_list": "list",
        "list_item": "list_item",
        "thead": "table_head",
        "tbody": "table_body",
        "tr": "table_row",
        "th": "table_header_cell",
        "td": "table_cell",
        "heading": "heading",
    }.get(name, name)


def _inline_kind(token_type: str) -> str:
    return {
        "em_open": "emphasis",
        "strong_open": "strong",
        "s_open": "strikethrough",
        "link_open": "link",
    }.get(token_type, token_type.removesuffix("_open"))


def _parse_inline_tokens(tokens: list[object] | None) -> tuple[MarkdownNode, ...]:
    """Converte o fluxo de tokens inline aninhados em nós da AST."""
    root: list[_MutableNode] = []
    stack: list[list[_MutableNode]] = [root]

    for token in tokens or []:
        token_type = str(getattr(token, "type", ""))
        nesting = int(getattr(token, "nesting", 0))
        content = str(getattr(token, "content", "") or "")

        if nesting == 1:
            node = _MutableNode(_inline_kind(token_type), attributes=_copy_attrs(token))
            stack[-1].append(node)
            stack.append(node.children)
            continue

        if nesting == -1:
            if len(stack) > 1:
                stack.pop()
            continue

        if token_type == "image":
            alt = content
            if not alt:
                alt = "".join(
                    str(getattr(child, "content", "") or "")
                    for child in (getattr(token, "children", None) or [])
                )
            stack[-1].append(
                _MutableNode("image", text=html.unescape(alt), attributes=_copy_attrs(token))
            )
        elif token_type in {"softbreak", "hardbreak"}:
            stack[-1].append(
                _MutableNode("inline_break", attributes={"hard": token_type == "hardbreak"})
            )
        elif token_type == "html_inline":
            if _HTML_INPUT.search(content):
                stack[-1].append(
                    _MutableNode("task_checkbox", attributes={
                        "checked": bool(_HTML_CHECKED.search(content))
                    })
                )
            elif _HTML_BREAK.search(content):
                stack[-1].append(_MutableNode("inline_break", attributes={"hard": True}))
            # Tags HTML são marcação, não palavras para pronunciar.
        elif token_type in {"text", "code_inline", "math_inline"}:
            stack[-1].append(_MutableNode("text", text=html.unescape(content)))
        elif content:
            stack[-1].append(_MutableNode("text", text=html.unescape(content)))

    return tuple(_freeze(node) for node in root)


def _freeze(node: _MutableNode) -> MarkdownNode:
    return MarkdownNode(
        kind=node.kind,
        text=node.text,
        attributes=dict(node.attributes),
        children=tuple(_freeze(child) for child in node.children),
    )


def _thaw(nodes: tuple[MarkdownNode, ...]) -> tuple[_MutableNode, ...]:
    """Adapta nós inline imutáveis para a construção da árvore superior."""
    return tuple(_MutableNode(
        node.kind,
        text=node.text,
        attributes=dict(node.attributes),
        children=list(_thaw(node.children)),
    ) for node in nodes)



_MARKDOWN_BLOCK_PATTERN = re.compile(
    r"(?m)^\s*(?:"
    r"#{1,6}\s+|"
    r">\s?|"
    r"(?:[-+*]|\d+[.)])\s+|"
    r"`{3,}|~{3,}|"
    r"(?:[-*_]\s*){3,}$"
    r")"
)
_MARKDOWN_TABLE_PATTERN = re.compile(
    r"(?m)^\s*\|?.*\|.*\n\s*\|?\s*:?-{3,}:?\s*(?:\|.*)?$"
)
_MARKDOWN_INLINE_PATTERN = re.compile(
    r"!?\[[^\n\]]+\]\([^)]+\)"
    r"|(?<!\w)(?:\*\*|__)[^\n]+?(?:\*\*|__)"
    r"|(?<!\w)(?:\*|_)[^\s_][^\n]*?[*_]"
    r"|`[^`\n]+`"
)


def looks_like_markdown(source: str) -> bool:
    """Detecta construções Markdown comuns sem exigir extensão de arquivo.

    A detecção é conservadora: texto corrido sem marcadores estruturais continua
    sendo tratado como texto simples. Blocos e marcação inline reconhecíveis
    ativam a conversão para fala.
    """
    if not isinstance(source, str):
        raise TypeError("O conteúdo precisa ser uma string.")
    text = source.strip().lstrip("\ufeff")
    if not text:
        return False
    return bool(
        _MARKDOWN_BLOCK_PATTERN.search(text)
        or _MARKDOWN_TABLE_PATTERN.search(text)
        or _MARKDOWN_INLINE_PATTERN.search(text)
    )


def parse_markdown_ast(source: str) -> tuple[MarkdownNode, ...]:
    """Analisa Markdown e retorna uma AST imutável, sem executar HTML."""
    if not isinstance(source, str):
        raise TypeError("O conteúdo Markdown precisa ser uma string.")
    if not source.strip():
        return ()

    source = source.lstrip("\ufeff")
    front_matter = _FRONT_MATTER.match(source)
    metadata = front_matter.group(0).strip() if front_matter else ""
    if front_matter:
        source = source[front_matter.end():]

    # O parser fornece tokens estruturados. O HTML nunca é renderizado em navegador.
    parser = MarkdownIt("commonmark", {"html": True, "linkify": False})
    parser.enable(["table", "strikethrough"])
    tokens = parser.parse(source)

    root: list[_MutableNode] = []
    stack: list[list[_MutableNode]] = [root]
    for token in tokens:
        token_type = str(getattr(token, "type", ""))
        nesting = int(getattr(token, "nesting", 0))
        if nesting == 1:
            kind = _block_kind(token_type)
            attrs = _copy_attrs(token)
            tag = str(getattr(token, "tag", "") or "")
            if kind == "heading" and tag.startswith("h") and tag[1:].isdigit():
                attrs["level"] = int(tag[1:])
            if kind == "list":
                attrs["ordered"] = token_type.startswith("ordered_")
            node = _MutableNode(kind, attributes=attrs)
            stack[-1].append(node)
            stack.append(node.children)
        elif nesting == -1:
            if len(stack) > 1:
                stack.pop()
        elif token_type == "inline":
            inline_nodes = _parse_inline_tokens(getattr(token, "children", None))
            stack[-1].append(
                _MutableNode("inline", children=list(_thaw(inline_nodes)))
            )
        elif token_type in {"fence", "code_block"}:
            stack[-1].append(_MutableNode(
                "code_block",
                text=str(getattr(token, "content", "") or ""),
                attributes={"info": str(getattr(token, "info", "") or "").strip()},
            ))
        elif token_type == "html_block":
            stack[-1].append(_MutableNode("html_block"))
        elif token_type == "hr":
            stack[-1].append(_MutableNode("thematic_break"))

    nodes = tuple(_freeze(node) for node in root)
    if metadata:
        return (MarkdownNode("front_matter", text=metadata), *nodes)
    return nodes


def _inline_text(node: MarkdownNode, *, include_link_targets: bool = False) -> str:
    if node.kind == "text":
        return node.text
    if node.kind == "image":
        alt = node.text.strip()
        return f"Imagem: {alt}" if alt else ""
    if node.kind in {"inline_break", "task_checkbox"}:
        return " " if node.kind == "inline_break" else ""

    label = "".join(
        _inline_text(child, include_link_targets=include_link_targets)
        for child in node.children
    )
    label = re.sub(r"\s+", " ", label).strip()
    if node.kind == "link" and include_link_targets:
        target = str(node.attributes.get("href", "")).strip()
        if target and target != label:
            return f"{label} ({target})".strip()
    return label


def _ensure_sentence(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""
    if cleaned[-1] not in ".!?…;:":
        cleaned += "."
    return cleaned


def _inline_from_block(node: MarkdownNode, *, include_link_targets: bool) -> str:
    return " ".join(
        part for part in (
            _inline_text(child, include_link_targets=include_link_targets)
            for child in node.children
        ) if part
    )


def _list_items(node: MarkdownNode) -> list[MarkdownNode]:
    return [child for child in node.children if child.kind == "list_item"]


def _walk(node: MarkdownNode):
    yield node
    for child in node.children:
        yield from _walk(child)


def _render_list(
    node: MarkdownNode,
    *,
    depth: int,
    include_code: bool,
    announce_code: bool,
    include_link_targets: bool,
) -> list[str]:
    rendered: list[str] = []
    ordered = bool(node.attributes.get("ordered", False))
    try:
        start = int(node.attributes.get("start", 1) or 1)
    except (TypeError, ValueError):
        start = 1

    for offset, item in enumerate(_list_items(node)):
        paragraphs = [child for child in item.children if child.kind == "paragraph"]
        main_text = " ".join(
            _inline_from_block(paragraph, include_link_targets=include_link_targets)
            for paragraph in paragraphs
        ).strip()

        task_status = ""
        checkbox = next((
            descendant for paragraph in paragraphs
            for descendant in _walk(paragraph)
            if descendant.kind == "task_checkbox"
        ), None)
        marker = _TASK_MARKER.match(main_text)
        if checkbox is not None:
            task_status = (
                "Concluído: " if checkbox.attributes.get("checked") else "Pendente: "
            )
        elif marker:
            task_status = "Concluído: " if marker.group(1).lower() == "x" else "Pendente: "
            main_text = _TASK_MARKER.sub("", main_text, count=1)

        if main_text:
            prefix = f"{start + offset}. " if ordered else ("Subitem: " if depth else "")
            rendered.append(_ensure_sentence(f"{prefix}{task_status}{main_text}"))

        for child in item.children:
            if child.kind == "list":
                rendered.extend(_render_list(
                    child,
                    depth=depth + 1,
                    include_code=include_code,
                    announce_code=announce_code,
                    include_link_targets=include_link_targets,
                ))
            elif child.kind == "code_block":
                rendered.extend(_render_block(
                    child,
                    depth=depth + 1,
                    include_code=include_code,
                    announce_code=announce_code,
                    include_link_targets=include_link_targets,
                ))
    return rendered


def _table_rows(node: MarkdownNode) -> tuple[list[MarkdownNode], list[MarkdownNode]]:
    header_rows: list[MarkdownNode] = []
    body_rows: list[MarkdownNode] = []
    for section in node.children:
        if section.kind == "table_head":
            header_rows.extend(child for child in section.children if child.kind == "table_row")
        elif section.kind == "table_body":
            body_rows.extend(child for child in section.children if child.kind == "table_row")
        elif section.kind == "table_row":
            body_rows.append(section)
    return header_rows, body_rows


def _render_table(node: MarkdownNode, *, include_link_targets: bool) -> list[str]:
    header_rows, body_rows = _table_rows(node)
    header = [
        _inline_from_block(cell, include_link_targets=include_link_targets)
        for cell in (header_rows[0].children if header_rows else [])
        if cell.kind in {"table_header_cell", "table_cell"}
    ]
    lines = ["Tabela."]
    if not body_rows and header:
        lines.append(_ensure_sentence("Colunas: " + "; ".join(header)))
    for row in body_rows:
        values = [
            _inline_from_block(cell, include_link_targets=include_link_targets)
            for cell in row.children
            if cell.kind in {"table_header_cell", "table_cell"}
        ]
        pairs = []
        for index, value in enumerate(values):
            if not value:
                continue
            label = (
                header[index]
                if index < len(header) and header[index]
                else f"Coluna {index + 1}"
            )
            pairs.append(f"{label}: {value}" if header else value)
        if pairs:
            lines.append(_ensure_sentence("; ".join(pairs)))
    return lines if len(lines) > 1 else []


def _render_block(
    node: MarkdownNode,
    *,
    depth: int,
    include_code: bool,
    announce_code: bool,
    include_link_targets: bool,
) -> list[str]:
    kind = node.kind
    if kind in {"front_matter", "html_block", "thematic_break"}:
        return []
    if kind in {"paragraph", "heading", "inline"}:
        text = _inline_from_block(node, include_link_targets=include_link_targets)
        sentence = _ensure_sentence(text)
        return [sentence] if sentence else []
    if kind == "list":
        return _render_list(
            node,
            depth=depth,
            include_code=include_code,
            announce_code=announce_code,
            include_link_targets=include_link_targets,
        )
    if kind == "blockquote":
        parts = _render_blocks(
            node.children,
            depth=depth,
            include_code=include_code,
            announce_code=announce_code,
            include_link_targets=include_link_targets,
        )
        if parts:
            parts[0] = "Citação: " + parts[0]
        return parts
    if kind == "table":
        return _render_table(node, include_link_targets=include_link_targets)
    if kind == "code_block":
        info = str(node.attributes.get("info", "")).split()
        language = info[0] if info else ""
        if include_code and node.text.strip():
            prefix = f"Código {language}: " if language else "Código: "
            return [_ensure_sentence(prefix + node.text)]
        if announce_code:
            label = f" em {language}" if language else ""
            return [f"Bloco de código{label} omitido."]
        return []
    return _render_blocks(
        node.children,
        depth=depth,
        include_code=include_code,
        announce_code=announce_code,
        include_link_targets=include_link_targets,
    )


def _render_blocks(
    nodes: tuple[MarkdownNode, ...],
    *,
    depth: int = 0,
    include_code: bool = False,
    announce_code: bool = True,
    include_link_targets: bool = False,
) -> list[str]:
    output: list[str] = []
    for node in nodes:
        output.extend(_render_block(
            node,
            depth=depth,
            include_code=include_code,
            announce_code=announce_code,
            include_link_targets=include_link_targets,
        ))
    return output


def render_markdown_ast(
    nodes: tuple[MarkdownNode, ...],
    *,
    include_code: bool = False,
    announce_code: bool = True,
    include_link_targets: bool = False,
) -> str:
    """Renderiza a AST como texto simples adequado à preparação para fala."""
    blocks = _render_blocks(
        nodes,
        include_code=include_code,
        announce_code=announce_code,
        include_link_targets=include_link_targets,
    )
    return "\n\n".join(block for block in blocks if block).strip()


def markdown_to_speech(
    source: str,
    *,
    include_code: bool = False,
    announce_code: bool = True,
    include_link_targets: bool = False,
) -> str:
    """Converte Markdown em texto de narração sem modificar o documento original."""
    ast = parse_markdown_ast(source)
    return render_markdown_ast(
        ast,
        include_code=include_code,
        announce_code=announce_code,
        include_link_targets=include_link_targets,
    )
