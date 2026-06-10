"""
poc/chunker.py — Semantic chunker for the Agentic AI Testing Framework POC.

Ingestion pipeline step:
  repo_walker.walk_repo() → [file_info, ...]
                          → chunk_file(file_info) → [chunk_dict, ...]
                          → embedder.embed_and_upsert(chunks)

Only the skeleton (imports, parser setup, constants, TypedDict, and stub
function) is implemented here. Chunking logic is added in the next step.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import logging
import os
import re
from typing import TypedDict

# ---------------------------------------------------------------------------
# Tree-sitter — pinned versions
#   tree-sitter==0.21.3
#   tree-sitter-javascript==0.21.3   (covers .js and .jsx)
#   tree-sitter-typescript==0.21.2   (covers .ts and .tsx; 0.21.3 not published)
# ---------------------------------------------------------------------------
from tree_sitter import Language, Parser
import tree_sitter_javascript as tsjs
import tree_sitter_typescript as tsts

# ---------------------------------------------------------------------------
# tiktoken — token counting (gpt-4 tokenizer ≈ Nomic's tokenizer in practice)
# ---------------------------------------------------------------------------
import tiktoken

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Parser setup — loaded ONCE at module level, reused for every file
# ---------------------------------------------------------------------------
JS_LANGUAGE:  Language = Language(tsjs.language(),             "javascript")
TS_LANGUAGE:  Language = Language(tsts.language_typescript(), "typescript")
TSX_LANGUAGE: Language = Language(tsts.language_tsx(),        "tsx")

_js_parser = Parser()
_js_parser.set_language(JS_LANGUAGE)

_ts_parser = Parser()
_ts_parser.set_language(TS_LANGUAGE)

_tsx_parser = Parser()
_tsx_parser.set_language(TSX_LANGUAGE)

# Map file extension → (parser, language) pair
_PARSER_MAP: dict[str, tuple[Parser, Language]] = {
    ".js":  (_js_parser,  JS_LANGUAGE),
    ".jsx": (_js_parser,  JS_LANGUAGE),
    ".ts":  (_ts_parser,  TS_LANGUAGE),
    ".tsx": (_tsx_parser, TSX_LANGUAGE),
}

# ---------------------------------------------------------------------------
# Tokenizer — shared instance, not thread-safe but fine for single-threaded use
# ---------------------------------------------------------------------------
_tokenizer = tiktoken.encoding_for_model("gpt-4")


def count_tokens(text: str) -> int:
    """Return the number of GPT-4 tokens in *text*."""
    return len(_tokenizer.encode(text))


# ---------------------------------------------------------------------------
# Directory classification config
# Chunker owns these; they are NOT in config.py.
# ---------------------------------------------------------------------------
CONTROLLER_DIRS: list[str] = ["controllers", "handlers", "services"]
UTILITY_DIRS:    list[str] = ["utils", "utilities", "helpers", "lib"]
MIDDLEWARE_DIRS: list[str] = ["middleware", "middlewares"]
SOCKET_DIRS:     list[str] = ["sockets", "socket", "websockets"]

# Token limits
TOKEN_MIN:      int = 50    # chunks below this are discarded
TOKEN_MAX:      int = 800   # chunks above this are hard-truncated


# ---------------------------------------------------------------------------
# Chunk schema
# Every key must be present on every returned dict — use null/empty defaults.
# ---------------------------------------------------------------------------
class ChunkDict(TypedDict):
    text:          str              # chunk text sent to the embedder
    file_path:     str              # absolute path
    relative_path: str              # relative to repo root
    chunk_type:    str              # component | component_ui | route | controller |
                                    # model | middleware | utility | schema | existing_test
    symbol_name:   str | None       # function/class/route name, or None
    http_method:   str | None       # GET | POST | PUT | DELETE | PATCH | None
    route_path:    str | None       # express route string, or None
    form_fields:   list[str] | None # component only; [] if none; None otherwise
    button_labels: list[str] | None # component only; [] if none; None otherwise
    nav_triggers:  list[str] | None # component only; [] if none; None otherwise
    sql_role:      str | None       # migration | seed | schema | None
    imports:       list[str]        # module paths imported by this file
    line_start:    int              # 1-indexed line where this chunk begins
    truncated:     bool             # True if text was cut at TOKEN_MAX
    parse_method:  str              # "ast" | "regex_fallback"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

# Regex to detect and split SQL object boundaries
_SQL_SPLIT_RE = re.compile(
    r'(CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|PROCEDURE|TRIGGER))',
    re.IGNORECASE,
)
_SQL_NAME_RE = re.compile(
    r'CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|PROCEDURE|TRIGGER)\s+'
    r'(?:IF\s+NOT\s+EXISTS\s+)?`?(\w+)`?',
    re.IGNORECASE,
)
_SQL_KIND_RE = re.compile(
    r'CREATE\s+(?:OR\s+REPLACE\s+)?(TABLE|PROCEDURE|TRIGGER)',
    re.IGNORECASE,
)

# Test-file path patterns
_TEST_SUFFIXES = (
    ".test.js", ".test.ts", ".test.tsx", ".test.jsx",
    ".spec.js", ".spec.ts", ".spec.tsx", ".spec.jsx",
)


def _base_chunk(file_info: dict, *, chunk_type: str) -> ChunkDict:
    """Return a ChunkDict populated with file-level fields; caller fills the rest."""
    return ChunkDict(
        text="",
        file_path=file_info["file_path"],
        relative_path=file_info["relative_path"],
        chunk_type=chunk_type,
        symbol_name=None,
        http_method=None,
        route_path=None,
        form_fields=None,
        button_labels=None,
        nav_triggers=None,
        sql_role=None,
        imports=[],
        line_start=1,
        truncated=False,
        parse_method="ast",
    )


def _is_test_file(file_info: dict) -> bool:
    """Return True if the file matches any test-file path pattern."""
    filename = os.path.basename(file_info["file_path"])
    if any(filename.endswith(sfx) for sfx in _TEST_SUFFIXES):
        return True
    # Check every path segment for __tests__
    parts = re.split(r'[\\/]', file_info["relative_path"])
    return "__tests__" in parts


def _detect_sql_role(filename: str) -> str:
    name_lower = filename.lower()
    if "migration" in name_lower:
        return "migration"
    if "seed" in name_lower or "seeder" in name_lower:
        return "seed"
    return "schema"


def _chunk_sql(file_info: dict) -> list[ChunkDict]:
    """Chunk a .sql file by splitting on CREATE TABLE / PROCEDURE / TRIGGER."""
    content: str = file_info["content"]
    filename = os.path.basename(file_info["file_path"])
    sql_role = _detect_sql_role(filename)

    # Split on every CREATE keyword, keeping the delimiter
    parts = _SQL_SPLIT_RE.split(content)
    # parts alternates: [pre-text, "CREATE TABLE", body, "CREATE TABLE", body, ...]
    # Rebuild contiguous blocks: each block starts with the CREATE keyword
    blocks: list[str] = []
    i = 0
    # Skip any text before the first CREATE
    while i < len(parts) and not _SQL_SPLIT_RE.fullmatch(parts[i].strip()):
        i += 1
    while i < len(parts) - 1:
        keyword = parts[i]        # e.g. "CREATE TABLE"
        body    = parts[i + 1]    # everything up to next keyword
        blocks.append(keyword + body)
        i += 2

    chunks: list[ChunkDict] = []
    line_cursor = 1

    for block in blocks:
        block = block.strip()
        if not block:
            continue

        name_match = _SQL_NAME_RE.match(block)
        symbol_name = name_match.group(1) if name_match else None

        chunk = _base_chunk(file_info, chunk_type="schema")
        chunk["text"]        = block
        chunk["symbol_name"] = symbol_name
        chunk["sql_role"]    = sql_role
        chunk["line_start"]  = line_cursor
        chunk["truncated"]   = False
        chunk["parse_method"] = "ast"  # regex, but no fallback concept for SQL

        chunks.append(chunk)
        line_cursor += block.count("\n") + 1

    return chunks


# ═══════════════════════════════════════════════════════════════════════════════
# JS / TS chunker — Steps 1 & 2
# ═══════════════════════════════════════════════════════════════════════════════

# ── tiny AST helpers ─────────────────────────────────────────────────────────

def _walk(node):
    """Depth-first generator over every node in the subtree."""
    yield node
    for child in node.children:
        yield from _walk(child)


def _walk_range(node, start_0: int, end_0: int):
    """Depth-first walk, pruning subtrees entirely outside [start_0, end_0] (0-indexed lines)."""
    if node.end_point[0] < start_0 or node.start_point[0] > end_0:
        return
    yield node
    for child in node.children:
        yield from _walk_range(child, start_0, end_0)


def _text(node, src: bytes) -> str:
    """Return UTF-8 decoded source text for *node*."""
    return src[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _has_jsx(node) -> bool:
    """Return True if any node in the subtree is a JSX element or fragment."""
    for n in _walk(node):
        if n.type in ("jsx_element", "jsx_self_closing_element", "jsx_fragment"):
            return True
    return False


def _first_string_arg(call_node, src: bytes) -> str | None:
    """
    Return the unquoted text of the first string-literal argument of a
    call_expression, or None if the first argument is not a string literal.
    """
    args = call_node.child_by_field_name("arguments")
    if args is None:
        return None
    for child in args.named_children:
        if child.type == "string":
            return _text(child, src).strip("\"'`")
        return None     # first real arg is not a string literal
    return None


def _param_names(fn_node, src: bytes) -> set[str]:
    """Return the set of bare identifier names appearing in function parameters."""
    params = (fn_node.child_by_field_name("parameters")
              or fn_node.child_by_field_name("parameter"))
    if params is None:
        return set()
    return {_text(n, src) for n in _walk(params) if n.type == "identifier"}


def _classify_dir(relative_path: str) -> str:
    """Return chunk_type ('controller' | 'middleware' | 'utility') from path."""
    parts = set(re.split(r"[\\/]", relative_path.lower()))
    if parts & set(MIDDLEWARE_DIRS):
        return "middleware"
    if parts & set(CONTROLLER_DIRS):
        return "controller"
    if parts & set(SOCKET_DIRS):
        return "utility"
    return "utility"


def _iter_top_level(root):
    """
    Yield (inner_node, is_exported, wrapper_or_None) for each top-level node.

    export_statement is unwrapped: the inner declaration is yielded with
    is_exported=True and wrapper pointing at the export_statement (for
    accurate start-line capture).  bare `export { ... }` and
    `export default <identifier>` are skipped.
    """
    for child in root.children:
        if child.type == "export_statement":
            decl = child.child_by_field_name("declaration")
            if decl is not None:
                yield decl, True, child
                continue
            val = child.child_by_field_name("value")
            # `export default SomeIdentifier` — not a declaration, skip
            if val is not None and val.type not in ("identifier",):
                yield val, True, child
        else:
            yield child, False, None


# ── boundary record constructor ───────────────────────────────────────────────

def _bd(start: int, end: int, chunk_type: str, *,
        symbol_name=None, http_method=None, route_path=None) -> dict:
    """Create a boundary record (line numbers are 0-indexed)."""
    return {
        "start_line":  start,
        "end_line":    end,
        "chunk_type":  chunk_type,
        "symbol_name": symbol_name,
        "http_method": http_method,
        "route_path":  route_path,
    }


# ── Step 1: import extraction ─────────────────────────────────────────────────

def _extract_imports(root, src: bytes) -> list[str]:
    """
    Walk the full AST and return a deduplicated, order-preserving list of
    imported module path strings (ES import + CommonJS require).
    """
    seen: dict[str, None] = {}
    for node in _walk(root):
        if node.type == "import_statement":
            source = node.child_by_field_name("source")
            if source:
                seen[_text(source, src).strip("\"'`")] = None

        elif node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn and fn.type == "identifier" and _text(fn, src) == "require":
                args = node.child_by_field_name("arguments")
                if args:
                    for child in args.named_children:
                        if child.type == "string":
                            seen[_text(child, src).strip("\"'`")] = None
                        break   # first arg only
    return list(seen)


# ── Step 2 node-type sub-detectors ────────────────────────────────────────────

_HTTP_METHODS = frozenset({"get", "post", "put", "delete", "patch"})


def _check_route(call_node, src: bytes) -> dict | None:
    """Detect router.METHOD(...) or app.METHOD(...) — returns boundary or None."""
    fn = call_node.child_by_field_name("function")
    if fn is None or fn.type != "member_expression":
        return None
    obj  = fn.child_by_field_name("object")
    prop = fn.child_by_field_name("property")
    if obj is None or prop is None:
        return None
    obj_t  = _text(obj, src)
    prop_t = _text(prop, src)
    if obj_t not in ("router", "app") or prop_t not in _HTTP_METHODS:
        return None
    http_method = prop_t.upper()
    route_path  = _first_string_arg(call_node, src)
    symbol_name = f"{http_method} {route_path}" if route_path else http_method
    return _bd(call_node.start_point[0], call_node.end_point[0], "route",
               symbol_name=symbol_name, http_method=http_method,
               route_path=route_path)


def _check_app_use(call_node, src: bytes) -> dict | None:
    """Detect app.use(...) middleware registration."""
    fn = call_node.child_by_field_name("function")
    if fn is None or fn.type != "member_expression":
        return None
    obj  = fn.child_by_field_name("object")
    prop = fn.child_by_field_name("property")
    if obj is None or prop is None:
        return None
    if _text(obj, src) != "app" or _text(prop, src) != "use":
        return None
    return _bd(call_node.start_point[0], call_node.end_point[0],
               "middleware", symbol_name="app.use")


def _check_sequelize_define(call_node, src: bytes) -> dict | None:
    """Detect sequelize.define('ModelName', {...})."""
    fn = call_node.child_by_field_name("function")
    if fn is None or fn.type != "member_expression":
        return None
    obj  = fn.child_by_field_name("object")
    prop = fn.child_by_field_name("property")
    if obj is None or prop is None:
        return None
    # Tolerate any casing of the sequelize instance variable
    if _text(prop, src) != "define":
        return None
    if "sequelize" not in _text(obj, src).lower():
        return None
    return _bd(call_node.start_point[0], call_node.end_point[0], "model",
               symbol_name=_first_string_arg(call_node, src))


def _check_mongoose(val_node, src: bytes,
                    parent_var_name: str | None = None) -> dict | None:
    """
    Detect mongoose.model(...) [call_expression] or new Schema(...) [new_expression].
    *val_node* is the value side of a variable_declarator, or a top-level call.
    """
    if val_node.type == "new_expression":
        ctor = val_node.child_by_field_name("constructor")
        if ctor and _text(ctor, src) == "Schema":
            return _bd(val_node.start_point[0], val_node.end_point[0], "model",
                       symbol_name=parent_var_name)

    if val_node.type == "call_expression":
        fn = val_node.child_by_field_name("function")
        if fn and fn.type == "member_expression":
            obj  = fn.child_by_field_name("object")
            prop = fn.child_by_field_name("property")
            if obj and prop and _text(obj, src) == "mongoose" \
                    and _text(prop, src) == "model":
                symbol = _first_string_arg(val_node, src) or parent_var_name
                return _bd(val_node.start_point[0], val_node.end_point[0],
                           "model", symbol_name=symbol)
    return None


def _check_function_decl(fn_node, src: bytes, is_exported: bool,
                          is_mw_dir: bool, rel_path: str,
                          sl: int, el: int) -> dict | None:
    """Classify a function_declaration node (c / d / e)."""
    name_node = fn_node.child_by_field_name("name")
    if name_node is None:
        return None
    name = _text(name_node, src)

    # c — middleware: (req, res, next) parameter signature
    if {"req", "res", "next"} <= _param_names(fn_node, src):
        return _bd(sl, el, "middleware", symbol_name=name)

    # d — React component: uppercase name + JSX in body
    body = fn_node.child_by_field_name("body")
    if name[0].isupper() and body and _has_jsx(body):
        return _bd(sl, el, "component", symbol_name=name)

    # e — exported utility/controller, or any named fn in a classified dir
    if is_exported or _is_in_classified_dir(rel_path):
        ct = "middleware" if is_mw_dir else _classify_dir(rel_path)
        return _bd(sl, el, ct, symbol_name=name)

    return None


def _check_var_declarator(decl_node, vd_node, src: bytes, is_exported: bool,
                           is_mw_dir: bool, rel_path: str) -> dict | None:
    """
    Classify a variable_declarator whose value is an arrow_function (c / d / e).
    *decl_node* is the wrapping lexical/variable_declaration (used for line range).
    """
    name_node = vd_node.child_by_field_name("name")
    val_node  = vd_node.child_by_field_name("value")
    if name_node is None or val_node is None:
        return None
    if val_node.type != "arrow_function":
        return None     # mongoose / call patterns handled upstream

    name = _text(name_node, src)
    sl   = decl_node.start_point[0]
    el   = decl_node.end_point[0]

    # c — middleware: (req, res, next)
    if {"req", "res", "next"} <= _param_names(val_node, src):
        return _bd(sl, el, "middleware", symbol_name=name)

    # d — React component: uppercase + JSX in body
    body = val_node.child_by_field_name("body")
    if name[0].isupper() and body and _has_jsx(body):
        return _bd(sl, el, "component", symbol_name=name)

    # e — exported utility/controller, or any arrow fn in a classified dir
    if is_exported or _is_in_classified_dir(rel_path):
        ct = "middleware" if is_mw_dir else _classify_dir(rel_path)
        return _bd(sl, el, ct, symbol_name=name)

    return None


# ── CommonJS helpers ─────────────────────────────────────────────────────────

def _is_in_classified_dir(rel_path: str) -> bool:
    """Return True if the file lives inside a known controller/utility/middleware/socket dir."""
    parts = set(re.split(r"[\\/]", rel_path.lower()))
    return bool(
        (parts & set(CONTROLLER_DIRS))
        or (parts & set(UTILITY_DIRS))
        or (parts & set(MIDDLEWARE_DIRS))
        or (parts & set(SOCKET_DIRS))
    )


def _check_cjs_export(stmt_node, src: bytes, is_mw_dir: bool, rel_path: str) -> dict | None:
    """
    Detect CommonJS named-export patterns:
      module.exports.name = (req, res, next) => { ... }
      module.exports.name = async function() { ... }
      exports.name        = (req, res, next) => { ... }

    The object side must be exactly "module.exports" or "exports".
    The value side must be an arrow_function or function.
    Classifies by req/res/next params (→ middleware) or directory.
    """
    for expr in stmt_node.named_children:
        if expr.type != "assignment_expression":
            continue
        left  = expr.child_by_field_name("left")
        right = expr.child_by_field_name("right")
        if left is None or right is None:
            continue
        if right.type not in ("arrow_function", "function"):
            continue
        if left.type != "member_expression":
            continue

        obj  = left.child_by_field_name("object")
        prop = left.child_by_field_name("property")
        if obj is None or prop is None:
            continue

        obj_text = _text(obj, src)
        # Only handle module.exports.X or exports.X
        if obj_text not in ("module.exports", "exports"):
            continue

        name = _text(prop, src)

        if {"req", "res", "next"} <= _param_names(right, src):
            ct = "middleware"
        elif is_mw_dir:
            ct = "middleware"
        else:
            ct = _classify_dir(rel_path)

        return _bd(
            stmt_node.start_point[0], stmt_node.end_point[0],
            ct, symbol_name=name,
        )
    return None


# ── Step 2 orchestrator ───────────────────────────────────────────────────────

def _extract_boundaries(root, src: bytes, file_info: dict) -> list[dict]:
    """
    Walk top-level AST nodes and return a sorted list of boundary dicts.
    Sequelize class+init chunks are merged (Pattern 2).
    All line numbers are 0-indexed; callers convert to 1-indexed.
    """
    rel_path  = file_info["relative_path"]
    is_mw_dir = bool(
        set(re.split(r"[\\/]", rel_path.lower())) & set(MIDDLEWARE_DIRS)
    )

    boundaries:    list[dict]      = []
    claimed:       set[int]        = set()          # claimed 0-indexed start lines
    model_classes: dict[str, int]  = {}             # class_name → index in boundaries

    def _add(bd: dict | None) -> None:
        if bd is None:
            return
        if bd["start_line"] in claimed:
            return
        claimed.add(bd["start_line"])
        boundaries.append(bd)

    for node, is_exported, wrapper in _iter_top_level(root):
        t  = node.type
        # Use wrapper start so `export class Foo` includes the export keyword line
        sl = (wrapper or node).start_point[0]
        el = node.end_point[0]

        # ── expression_statement: routes, app.use, sequelize.define, mongoose,
        #    and CommonJS module.exports.name = fn ──────────────────────────────
        if t == "expression_statement":
            call_matched = False
            for expr in node.named_children:
                if expr.type != "call_expression":
                    continue
                bd = (_check_route(expr, src)
                      or _check_app_use(expr, src)
                      or _check_sequelize_define(expr, src)
                      or _check_mongoose(expr, src))
                if bd:
                    _add(bd)
                    call_matched = True
                break   # only first call_expression per statement
            if not call_matched:
                bd = _check_cjs_export(node, src, is_mw_dir, rel_path)
                if bd:
                    _add(bd)

        # ── class_declaration — Sequelize Pattern 1 ──────────────────────────
        elif t == "class_declaration":
            # tree-sitter-javascript 0.21.x stores the extends clause as a
            # class_heritage named child (NOT a "superclass" field).
            heritage = next(
                (nc for nc in node.named_children if nc.type == "class_heritage"),
                None,
            )
            if heritage:
                # class_heritage: [extends keyword, <superclass expression>]
                # The superclass expression is the last named child.
                sc_node = (heritage.named_children[-1]
                           if heritage.named_children else None)
                if sc_node:
                    sc = _text(sc_node, src)
                    if sc in ("Model", "Sequelize.Model") or sc.endswith(".Model"):
                        name_node  = node.child_by_field_name("name")
                        class_name = _text(name_node, src) if name_node else None
                        bd = _bd(sl, el, "model", symbol_name=class_name)
                        _add(bd)
                        if class_name:
                            model_classes[class_name] = len(boundaries) - 1
                        continue    # don't fall through to function classifiers

        # ── function_declaration ──────────────────────────────────────────────
        elif t == "function_declaration":
            _add(_check_function_decl(node, src, is_exported,
                                      is_mw_dir, rel_path, sl, el))

        # ── const/let/var with arrow_function or call ─────────────────────────
        elif t in ("lexical_declaration", "variable_declaration"):
            for vd in node.named_children:
                if vd.type != "variable_declarator":
                    continue

                val      = vd.child_by_field_name("value")
                name_nd  = vd.child_by_field_name("name")
                var_name = _text(name_nd, src) if name_nd else None

                # Mongoose: value is new Schema(...) or mongoose.model(...)
                if val and val.type in ("new_expression", "call_expression"):
                    bd = _check_mongoose(val, src, var_name)
                    if bd:
                        # Use the declaration's full line range
                        bd["start_line"] = sl
                        bd["end_line"]   = el
                        _add(bd)
                        continue

                # Arrow function → component / middleware / utility
                _add(_check_var_declarator(node, vd, src, is_exported,
                                           is_mw_dir, rel_path))

    # ── Sequelize Pattern 2: extend model chunk to include ClassName.init() ───
    # Look for top-level `ClassName.init(sequelize, DataTypes)` calls and
    # extend the matching model chunk's end_line if the call falls after it.
    if model_classes:
        for node, _, _w in _iter_top_level(root):
            if node.type != "expression_statement":
                continue
            for expr in node.named_children:
                if expr.type != "call_expression":
                    continue
                fn   = expr.child_by_field_name("function")
                if fn is None or fn.type != "member_expression":
                    break
                obj  = fn.child_by_field_name("object")
                prop = fn.child_by_field_name("property")
                if obj is None or prop is None:
                    break
                obj_t  = _text(obj, src)
                prop_t = _text(prop, src)
                if prop_t == "init" and obj_t in model_classes:
                    idx = model_classes[obj_t]
                    boundaries[idx]["end_line"] = max(
                        boundaries[idx]["end_line"], expr.end_point[0]
                    )
                break

    boundaries.sort(key=lambda b: b["start_line"])
    return boundaries


# ── Regex fallback ────────────────────────────────────────────────────────────

_FALLBACK_PATTERNS = re.compile(
    r"(?:export\s+)?(?:async\s+)?function\s+(\w+)\s*\("
    r"|(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s+)?\(.*?\)\s*=>"
    r"|(?:router|app)\.(get|post|put|delete|patch)\s*\("
    r"|class\s+(\w+)\s+extends\s+(?:Sequelize\.)?Model"
    r"|mongoose\.model\s*\(",
    re.MULTILINE,
)
_FALLBACK_MODEL_RE = re.compile(
    r"class\s+\w+\s+extends\s+(?:Sequelize\.)?Model|mongoose\.model\s*\("
)
_FALLBACK_ROUTE_RE = re.compile(
    r"(?:router|app)\.(get|post|put|delete|patch)\s*\("
)


def _regex_fallback(file_info: dict) -> list[ChunkDict]:
    """
    Simple line-boundary regex chunker invoked when AST parsing fails.
    Returns proper ChunkDicts; parse_method = "regex_fallback" on every chunk.
    """
    content: str  = file_info["content"]
    lines         = content.splitlines(keepends=True)
    rel_path      = file_info["relative_path"]

    # Collect 0-indexed boundary line numbers
    boundary_lines: list[int] = sorted({
        content[:m.start()].count("\n")
        for m in _FALLBACK_PATTERNS.finditer(content)
    })

    if not boundary_lines:
        return []

    chunks: list[ChunkDict] = []
    for i, start in enumerate(boundary_lines):
        end_excl = boundary_lines[i + 1] if i + 1 < len(boundary_lines) else len(lines)
        text     = "".join(lines[start:end_excl]).rstrip()
        if not text:
            continue
        snippet = text[:300]

        # Classify
        if _FALLBACK_MODEL_RE.search(snippet):
            chunk_type = "model"
        elif _FALLBACK_ROUTE_RE.search(snippet):
            chunk_type = "route"
        else:
            chunk_type = _classify_dir(rel_path)

        chunk = _base_chunk(file_info, chunk_type=chunk_type)
        chunk["text"]         = text
        chunk["line_start"]   = start + 1   # 1-indexed
        chunk["parse_method"] = "regex_fallback"
        chunk["truncated"]    = False
        chunks.append(chunk)

    return chunks


# ── UI anchor helpers (Step 4) ────────────────────────────────────────────────

def _get_jsx_tag(node, src: bytes) -> str | None:
    """Return the tag-name text for a jsx_element or jsx_self_closing_element."""
    if node.type == "jsx_element":
        open_tag = next(
            (c for c in node.children if c.type == "jsx_opening_element"), None
        )
        if open_tag:
            name_nd = open_tag.child_by_field_name("name")
            return _text(name_nd, src) if name_nd else None
    elif node.type == "jsx_self_closing_element":
        name_nd = node.child_by_field_name("name")
        return _text(name_nd, src) if name_nd else None
    return None


def _get_opening_element(node):
    """Return the jsx_opening_element child, or the node itself for self-closing."""
    if node.type == "jsx_element":
        return next(
            (c for c in node.children if c.type == "jsx_opening_element"), None
        )
    return node  # jsx_self_closing_element acts as its own opening


def _find_jsx_attr(opening, attr_name: str, src: bytes) -> str | None:
    """
    Find *attr_name* in a jsx_opening_element (or self-closing element).
    Returns the string value when it is a string literal or a
    jsx_expression wrapping one; None otherwise.

    Note: tree-sitter-javascript does NOT assign field names to
    jsx_attribute children — they are positional:
      children[0]  property_identifier  (attribute name)
      children[1]  '='                  (only when a value is present)
      children[2]  string | jsx_expression  (the value)
    """
    for child in _walk(opening):
        if child.type != "jsx_attribute":
            continue
        children = child.children
        if not children:
            continue
        if _text(children[0], src) != attr_name:
            continue
        if len(children) < 3:
            return None  # boolean attribute — no value
        val = children[2]
        if val.type == "string":
            return _text(val, src).strip("\"'`")
        if val.type == "jsx_expression":
            for inner in val.named_children:
                if inner.type == "string":
                    return _text(inner, src).strip("\"'`")
        return None   # non-string value — skip
    return None


_BUTTON_JSX_TAGS = frozenset({"button", "Button", "IconButton"})
_NAV_JSX_TAGS    = frozenset({"Link", "NavLink"})


def _extract_ui_anchors(
    root, src: bytes, start_0: int, end_0: int
) -> tuple[list[str], list[str], list[str]]:
    """
    Walk the AST within [start_0, end_0] (0-indexed lines) and return
    (form_fields, button_labels, nav_triggers), each deduplicated and
    order-preserving.  Callers set these to None for non-component chunks.
    """
    form_fields:   list[str] = []
    button_labels: list[str] = []
    nav_triggers:  list[str] = []
    ff_seen: set[str] = set()
    bl_seen: set[str] = set()
    nt_seen: set[str] = set()

    def _add(lst: list[str], seen: set[str], val: str | None) -> None:
        if val and val not in seen:
            seen.add(val)
            lst.append(val)

    for node in _walk_range(root, start_0, end_0):

        # ── form_fields: jsx_attribute whose name == "name" ──────────────────
        # tree-sitter-javascript jsx_attribute children are positional (no
        # field names): [0]=attr-name  [1]='='  [2]=value (string|jsx_expression)
        if node.type == "jsx_attribute":
            children = node.children
            if not children or _text(children[0], src) != "name":
                pass
            elif len(children) >= 3:
                val_nd = children[2]
                if val_nd.type == "string":
                    _add(form_fields, ff_seen, _text(val_nd, src).strip("\"'`"))
                elif val_nd.type == "jsx_expression":
                    for inner in val_nd.named_children:
                        if inner.type == "string":
                            _add(form_fields, ff_seen,
                                 _text(inner, src).strip("\"'`"))
                        break  # first child only

        # ── navigate() imperative calls ──────────────────────────────────────
        elif node.type == "call_expression":
            fn = node.child_by_field_name("function")
            if fn and fn.type == "identifier" and _text(fn, src) == "navigate":
                _add(nav_triggers, nt_seen, _first_string_arg(node, src))

        # ── JSX elements: button labels and nav triggers ─────────────────────
        elif node.type in ("jsx_element", "jsx_self_closing_element"):
            tag = _get_jsx_tag(node, src)
            if tag is None:
                continue
            opening = _get_opening_element(node)
            if opening is None:
                continue

            if tag in _BUTTON_JSX_TAGS:
                aria = _find_jsx_attr(opening, "aria-label", src)
                if node.type == "jsx_element":
                    for child in node.children:
                        if child.type == "jsx_text":
                            txt = _text(child, src).strip()
                            if txt:
                                _add(button_labels, bl_seen, txt)
                        elif child.type == "jsx_expression":
                            for inner in child.named_children:
                                if inner.type == "identifier":
                                    _add(button_labels, bl_seen,
                                         f"${_text(inner, src)}")
                                break  # first identifier per expression only
                if aria:
                    _add(button_labels, bl_seen, aria)

            elif tag in _NAV_JSX_TAGS:
                _add(nav_triggers, nt_seen, _find_jsx_attr(opening, "to", src))

            elif tag == "a":
                _add(nav_triggers, nt_seen, _find_jsx_attr(opening, "href", src))

    return form_fields, button_labels, nav_triggers


# ── Main JS/TS chunker ────────────────────────────────────────────────────────

def _find_top_return_line(root, comp_start_0: int, comp_end_0: int) -> int | None:
    """
    Find the 0-indexed start line of the top-level return_statement within a
    component's line range [comp_start_0, comp_end_0].

    Skips return_statements inside nested functions (useEffect callbacks,
    inner handlers). The component function itself starts AT comp_start_0
    so it is not excluded.

    Returns None if no top-level return is found.
    """
    result: list[int] = []

    def _walk(node) -> None:
        if node.start_point[0] > comp_end_0 or node.end_point[0] < comp_start_0:
            return
        if node.type == "return_statement":
            if node.start_point[0] >= comp_start_0 and not result:
                result.append(node.start_point[0])
            return  # don't recurse into return
        # Skip nested function bodies that start AFTER comp_start_0
        # (useEffect arrow callbacks, inner handlers)
        if (
            node.type in ("function_declaration", "arrow_function", "function")
            and node.start_point[0] > comp_start_0
        ):
            return
        for child in node.children:
            _walk(child)

    _walk(root)
    return result[0] if result else None


def _chunk_js_ts(file_info: dict) -> list[ChunkDict]:
    """
    AST-based chunker for .js / .jsx / .ts / .tsx.

    Steps 1–5 are fully implemented:
      1. Import extraction
      2. Boundary detection (routes, models, components, middleware, utilities)
      3. Chunk-text slicing from source lines
      4. UI-anchor extraction for component chunks
      5. Token enforcement (discard <50, keep 50-800, truncate >800)

    Falls back to regex chunker if tree-sitter raises any exception.
    """
    ext = file_info["extension"].lower()
    if ext not in _PARSER_MAP:
        return []

    parser, _ = _PARSER_MAP[ext]
    src_bytes  = file_info["content"].encode("utf-8")

    # ── Parse ────────────────────────────────────────────────────────────────
    try:
        tree = parser.parse(src_bytes)
    except Exception as exc:
        log.warning(
            "AST parse failed for %s (%s), falling back to regex chunker",
            file_info["file_path"], exc,
        )
        return _regex_fallback(file_info)

    # ── Step 1: imports ───────────────────────────────────────────────────────
    try:
        imports = _extract_imports(tree.root_node, src_bytes)
    except Exception as exc:
        log.warning(
            "Import extraction failed for %s (%s), falling back to regex chunker",
            file_info["file_path"], exc,
        )
        return _regex_fallback(file_info)

    # ── Step 2: boundary detection ────────────────────────────────────────────
    try:
        boundaries = _extract_boundaries(tree.root_node, src_bytes, file_info)
    except Exception as exc:
        log.warning(
            "Boundary extraction failed for %s (%s), falling back to regex chunker",
            file_info["file_path"], exc,
        )
        return _regex_fallback(file_info)

    log.debug(
        "%s → %d import(s), %d boundary/ies",
        file_info["relative_path"], len(imports), len(boundaries),
    )

    # ── Steps 3–5: text extraction, UI anchors, token enforcement ────────────
    lines: list[str] = file_info["content"].splitlines(keepends=True)
    chunks: list[ChunkDict] = []

    for bd in boundaries:
        start_0: int = bd["start_line"]   # 0-indexed
        end_0:   int = bd["end_line"]     # 0-indexed, inclusive

        # ── Component: always split at return() ───────────────────────────────
        if bd["chunk_type"] == "component":

            # UI anchors always from the full component range (never truncated)
            form_fields, button_labels, nav_triggers = _extract_ui_anchors(
                tree.root_node, src_bytes, start_0, end_0
            )

            ret_line = _find_top_return_line(tree.root_node, start_0, end_0)

            if ret_line is not None and ret_line > start_0:
                # ── Logic sub-chunk (before return) ──────────────────────────
                logic_text = "".join(lines[start_0 : ret_line]).rstrip()
                logic_tok  = count_tokens(logic_text)

                if logic_tok >= TOKEN_MIN:
                    logic_trunc = False
                    if logic_tok > TOKEN_MAX:
                        logic_text  = _tokenizer.decode(
                            _tokenizer.encode(logic_text)[:TOKEN_MAX]
                        )
                        logic_trunc = True
                        log.warning(
                            "component (logic) %s truncated at %d tokens"
                            " (%d tokens)", bd["symbol_name"], TOKEN_MAX, logic_tok,
                        )
                    c = _base_chunk(file_info, chunk_type="component")
                    c["text"]          = logic_text
                    c["symbol_name"]   = bd["symbol_name"]
                    c["http_method"]   = None
                    c["route_path"]    = None
                    c["form_fields"]   = form_fields
                    c["button_labels"] = button_labels
                    c["nav_triggers"]  = nav_triggers
                    c["imports"]       = imports
                    c["line_start"]    = start_0 + 1
                    c["truncated"]     = logic_trunc
                    c["parse_method"]  = "ast"
                    chunks.append(c)

                # ── UI sub-chunk (return block) ───────────────────────────────
                ui_text = "".join(lines[ret_line : end_0 + 1]).rstrip()
                ui_tok  = count_tokens(ui_text)

                if ui_tok >= TOKEN_MIN:
                    ui_trunc = False
                    if ui_tok > TOKEN_MAX:
                        ui_text  = _tokenizer.decode(
                            _tokenizer.encode(ui_text)[:TOKEN_MAX]
                        )
                        ui_trunc = True
                        log.warning(
                            "component_ui %s truncated at %d tokens"
                            " (%d tokens)", bd["symbol_name"], TOKEN_MAX, ui_tok,
                        )
                    c = _base_chunk(file_info, chunk_type="component_ui")
                    c["text"]          = ui_text
                    c["symbol_name"]   = bd["symbol_name"]
                    c["http_method"]   = None
                    c["route_path"]    = None
                    c["form_fields"]   = form_fields
                    c["button_labels"] = button_labels
                    c["nav_triggers"]  = nav_triggers
                    c["imports"]       = imports
                    c["line_start"]    = ret_line + 1
                    c["truncated"]     = ui_trunc
                    c["parse_method"]  = "ast"
                    chunks.append(c)

            else:
                # return() not found — single chunk fallback
                full_text = "".join(lines[start_0 : end_0 + 1]).rstrip()
                total_tok = count_tokens(full_text)
                truncated = False
                if total_tok > TOKEN_MAX:
                    full_text = _tokenizer.decode(
                        _tokenizer.encode(full_text)[:TOKEN_MAX]
                    )
                    truncated = True
                    log.warning(
                        "component %s truncated at %d tokens (%d tokens)",
                        bd["symbol_name"], TOKEN_MAX, total_tok,
                    )
                chunk = _base_chunk(file_info, chunk_type="component")
                chunk["text"]          = full_text
                chunk["symbol_name"]   = bd["symbol_name"]
                chunk["http_method"]   = None
                chunk["route_path"]    = None
                chunk["form_fields"]   = form_fields
                chunk["button_labels"] = button_labels
                chunk["nav_triggers"]  = nav_triggers
                chunk["imports"]       = imports
                chunk["line_start"]    = start_0 + 1
                chunk["truncated"]     = truncated
                chunk["parse_method"]  = "ast"
                chunks.append(chunk)
            continue

        # ── All other chunk types (route, controller, model, etc.) ────────────
        text = "".join(lines[start_0 : end_0 + 1]).rstrip()

        token_count = count_tokens(text)
        truncated   = False

        if token_count < TOKEN_MIN:
            # Route declarations carry their value in metadata (http_method,
            # route_path), not in token count — keep them regardless of size.
            if bd["chunk_type"] != "route":
                log.debug("Skipped tiny chunk: %s", bd["symbol_name"])
                continue
            log.debug(
                "Kept tiny route chunk (%d tokens): %s",
                token_count, bd["symbol_name"],
            )

        if token_count > TOKEN_MAX:
            text      = _tokenizer.decode(_tokenizer.encode(text)[:TOKEN_MAX])
            truncated = True
            log.warning(
                "%s %s truncated at %d tokens (%d tokens)",
                bd["chunk_type"], bd["symbol_name"], TOKEN_MAX, token_count,
            )

        chunk = _base_chunk(file_info, chunk_type=bd["chunk_type"])
        chunk["text"]          = text
        chunk["symbol_name"]   = bd["symbol_name"]
        chunk["http_method"]   = bd["http_method"]
        chunk["route_path"]    = bd["route_path"]
        chunk["form_fields"]   = None
        chunk["button_labels"] = None
        chunk["nav_triggers"]  = None
        chunk["imports"]       = imports
        chunk["line_start"]    = start_0 + 1
        chunk["truncated"]     = truncated
        chunk["parse_method"]  = "ast"
        chunks.append(chunk)

    # ── File-level fallback A ─────────────────────────────────────────────────
    # If the AST found boundaries but the token filter discarded every single
    # one (e.g. a file of one-liner API wrappers each < 50 tokens), emit the
    # entire file as one chunk rather than returning nothing.
    # Trigger: boundaries non-empty (AST found something) but chunks still empty.
    if not chunks and boundaries:
        full_text = file_info["content"].rstrip()
        total_tok = count_tokens(full_text)
        if total_tok >= TOKEN_MIN:
            truncated = False
            if total_tok > TOKEN_MAX:
                full_text = _tokenizer.decode(
                    _tokenizer.encode(full_text)[:TOKEN_MAX]
                )
                truncated = True
            ct = _classify_dir(file_info["relative_path"])
            fallback = _base_chunk(file_info, chunk_type=ct)
            fallback["text"]         = full_text
            fallback["symbol_name"]  = os.path.basename(file_info["file_path"])
            fallback["imports"]      = imports
            fallback["line_start"]   = 1
            fallback["truncated"]    = truncated
            fallback["parse_method"] = "ast"
            chunks.append(fallback)
            log.debug(
                "File-level fallback A chunk for %s (%d tok)",
                file_info["relative_path"], min(total_tok, TOKEN_MAX),
            )

    # ── File-level fallback B ─────────────────────────────────────────────────
    # If the AST found NO boundaries at all (axios interceptors, data arrays,
    # class definitions not matching ORM patterns, re-export objects, etc.) but
    # the file has enough content to be meaningful, emit the whole file as one
    # chunk.  This covers files like customHTTP.js (interceptors), NavItems.js
    # (navigation data), errors.js (custom Error subclasses), socketServer.js,
    # etc. that have real semantic value for test generation even though they
    # don't contain conventional function declarations.
    # Trigger: no boundaries found AND still no chunks.
    if not chunks and not boundaries:
        full_text = file_info["content"].rstrip()
        total_tok = count_tokens(full_text)
        if total_tok >= TOKEN_MIN:
            truncated = False
            if total_tok > TOKEN_MAX:
                full_text = _tokenizer.decode(
                    _tokenizer.encode(full_text)[:TOKEN_MAX]
                )
                truncated = True
            ct = _classify_dir(file_info["relative_path"])
            fallback = _base_chunk(file_info, chunk_type=ct)
            fallback["text"]         = full_text
            fallback["symbol_name"]  = os.path.basename(file_info["file_path"])
            fallback["imports"]      = imports
            fallback["line_start"]   = 1
            fallback["truncated"]    = truncated
            fallback["parse_method"] = "ast"
            chunks.append(fallback)
            log.debug(
                "File-level fallback B chunk for %s (%d tok)",
                file_info["relative_path"], min(total_tok, TOKEN_MAX),
            )

    return sorted(chunks, key=lambda c: c["line_start"])


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def chunk_file(file_info: dict) -> list[ChunkDict]:
    """
    Chunk a single file produced by repo_walker.walk_repo().

    Parameters
    ----------
    file_info : dict
        Keys: file_path, relative_path, content, sha256, extension
        (exactly the shape returned by walk_repo).

    Returns
    -------
    list[ChunkDict]
        Zero or more chunk dicts, each conforming to ChunkDict above.
        Ordered by line_start ascending.
        No two chunks from the same file overlap on line ranges.
    """
    ext      = file_info.get("extension", "").lower()
    filename = os.path.basename(file_info["file_path"])
    content: str = file_info.get("content", "")

    # ------------------------------------------------------------------
    # 0. Test file detection — MUST run before any other routing
    # ------------------------------------------------------------------
    if ext in {".js", ".jsx", ".ts", ".tsx"} and _is_test_file(file_info):
        chunk = _base_chunk(file_info, chunk_type="existing_test")
        chunk["text"]        = content
        chunk["symbol_name"] = filename
        chunk["truncated"]   = False
        chunk["parse_method"] = "ast"
        return [chunk]

    # ------------------------------------------------------------------
    # 1. Route by extension / filename
    # ------------------------------------------------------------------

    # --- .sql ---
    if ext == ".sql":
        return _chunk_sql(file_info)

    # --- .env.example ---
    if filename == ".env.example":
        chunk = _base_chunk(file_info, chunk_type="schema")
        chunk["text"]        = content
        chunk["symbol_name"] = ".env.example"
        chunk["truncated"]   = False
        return [chunk]

    # --- package.json (root only — walker already enforces root-only) ---
    if filename == "package.json":
        chunk = _base_chunk(file_info, chunk_type="schema")
        chunk["text"]        = content
        chunk["symbol_name"] = "package.json"
        chunk["truncated"]   = False
        return [chunk]

    # --- JS / TS source files ---
    if ext in {".js", ".jsx", ".ts", ".tsx"}:
        return _chunk_js_ts(file_info)

    # Unrecognised extension — return nothing (walker should have filtered these)
    log.debug("chunk_file: unrecognised extension %r for %s", ext, file_info["file_path"])
    return []


# ---------------------------------------------------------------------------
# __main__ — quick smoke-test on a single file
# Usage: python poc/chunker.py --file /path/to/file.tsx
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Chunk a single source file.")
    parser.add_argument("--file", required=True, help="Absolute path to the file to chunk.")
    args = parser.parse_args()

    # Build a minimal file_info dict so chunk_file() can be called directly
    abs_path = os.path.abspath(args.file)
    _, ext = os.path.splitext(abs_path)
    try:
        raw = open(abs_path, "rb").read()
        content = raw.decode("utf-8")
    except Exception as exc:
        print(f"ERROR: cannot read file: {exc}")
        raise SystemExit(1)

    file_info = {
        "file_path":     abs_path,
        "relative_path": os.path.basename(abs_path),
        "content":       content,
        "sha256":        "",   # not needed for chunking
        "extension":     ext,
    }

    chunks = chunk_file(file_info)

    if not chunks:
        print("No chunks produced (chunk_file() not yet implemented or file empty).")
        raise SystemExit(0)

    # --- summary ---
    parse_methods = {c["parse_method"] for c in chunks}
    print(f"\nParse method(s): {', '.join(sorted(parse_methods))}")
    print(f"Total chunks:    {len(chunks)}")

    from collections import Counter
    type_counts = Counter(c["chunk_type"] for c in chunks)
    print("Chunk types:")
    for ctype, n in sorted(type_counts.items()):
        print(f"  {ctype}: {n}")

    token_counts = [count_tokens(c["text"]) for c in chunks]
    print(f"\nToken distribution:")
    print(f"  min={min(token_counts)}  max={max(token_counts)}  "
          f"avg={sum(token_counts)/len(token_counts):.1f}")

    truncated = [c for c in chunks if c["truncated"]]
    if truncated:
        print(f"\nTruncated chunks ({len(truncated)}):")
        for c in truncated:
            print(f"  {c['symbol_name']}  ({count_tokens(c['text'])} tokens after cut)")
    else:
        print("\nNo truncated chunks.")

    print("\nFirst chunk metadata:")
    first = {k: v for k, v in chunks[0].items() if k != "text"}
    print(json.dumps(first, indent=2, default=str))
