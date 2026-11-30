import logging
import unicodedata

import pypandoc
from lxml import etree

from tangent_l.convert import get_slt_from_mathml
from tangent_l.matching import match_pattern_in_slt
from tangent_l.mathsymbol import MathSymbol

logger = logging.getLogger(__name__)


# Order matters: check multi-word variants before single-word variants
VARIANT_MAP = [
    ("SANS-SERIF BOLD ITALIC", "sans-serif-bold-italic"),
    ("SANS-SERIF BOLD", "bold-sans-serif"),
    ("SANS-SERIF ITALIC", "sans-serif-italic"),
    ("SANS-SERIF", "sans-serif"),
    ("BOLD ITALIC", "bold-italic"),
    ("BOLD SCRIPT", "bold-script"),
    ("BOLD FRAKTUR", "bold-fraktur"),
    ("DOUBLE-STRUCK", "double-struck"),
    ("SCRIPT", "script"),
    ("FRAKTUR", "fraktur"),
    ("MONOSPACE", "monospace"),
    ("BOLD", "bold"),
    ("ITALIC", "italic"),
]

# Legacy Letterlike Symbols (U+2100–U+214F) that lack "MATHEMATICAL" in their Unicode name
LEGACY_MATH_CHARS = {
    "\u2102": ("C", "double-struck"),   # ℂ
    "\u210A": ("g", "script"),          # ℊ
    "\u210B": ("H", "script"),          # ℋ
    "\u210C": ("H", "fraktur"),         # ℌ
    "\u210D": ("H", "double-struck"),   # ℍ
    "\u210E": ("h", "italic"),          # ℎ (Planck constant)
    "\u210F": ("\u0127", "italic"),     # ℏ (Planck constant over 2pi -> ħ)
    "\u2110": ("I", "script"),          # ℐ
    "\u2111": ("I", "fraktur"),         # ℑ
    "\u2112": ("L", "script"),          # ℒ
    "\u2113": ("l", "script"),          # ℓ
    "\u2115": ("N", "double-struck"),   # ℕ
    "\u2119": ("P", "double-struck"),   # ℙ
    "\u211A": ("Q", "double-struck"),   # ℚ
    "\u211B": ("R", "script"),          # ℛ
    "\u211C": ("R", "fraktur"),         # ℜ
    "\u211D": ("R", "double-struck"),   # ℝ
    "\u2124": ("Z", "double-struck"),   # ℤ
    "\u2128": ("Z", "fraktur"),         # ℨ
    "\u212C": ("B", "script"),          # ℬ
    "\u212D": ("C", "fraktur"),         # ℭ
    "\u212F": ("e", "script"),          # ℯ
    "\u2130": ("E", "script"),          # ℰ
    "\u2131": ("F", "script"),          # ℱ
    "\u2133": ("M", "script"),          # ℳ
    "\u2134": ("o", "script"),          # ℴ
}

TOKEN_TAGS_MATHML_TEXT = {"mi", "mn", "mo", "mtext", "ms"}

def mathml_to_latex(mathml_string: str) -> str:
    """Convert a MathML XML fragment to LaTeX.
    """
    try:
        latex = pypandoc.convert_text(mathml_string, 'latex', format='html')
        latex = latex.removeprefix("\\(").removesuffix("\\)\n")
        return latex
    except Exception as exc:
        logger.error("MathML to LaTeX conversion failed: %s", exc)
        return f"[LaTeX conversion error]{mathml_string}"


def latex_to_mathml(latex_string: str, as_string = True) -> str:
    """Convert a LaTeX math fragment to MathML.
    """
    try:
        latex_string = "\\("+latex_string+"\\)\n"
        mathml_str = pypandoc.convert_text(latex_string, 'html', format='latex', extra_args=['--mathml'])
        root = etree.fromstring(mathml_str)
        math_node = root[0] if root.tag == 'p' else root
        ns = '{http://www.w3.org/1998/Math/MathML}'
        etree.strip_elements(math_node, f'{ns}annotation')
        etree.strip_tags(math_node, f'{ns}semantics')
        if as_string:
            return etree.tostring(math_node, encoding='unicode')
        return etree
    except Exception as exc:
        logger.error("LaTeX to MathML conversion failed: %s", exc)
        if as_string:
            return f"[MathML conversion error]{latex_string}"
        else:
            return None

def parse_math_char(char: str) -> tuple[str, str | None]:
    """Returns (base_char, mathvariant) or (char, None) if unstyled."""
    if char in LEGACY_MATH_CHARS:
        return LEGACY_MATH_CHARS[char]

    name = unicodedata.name(char, "")
    if "MATHEMATICAL" in name:
        base_char = unicodedata.normalize("NFKD", char)
        for keyword, variant in VARIANT_MAP:
            if keyword in name:
                return base_char, variant
        return base_char, "normal"

    return char, None

def group_runs(text: str) -> list[tuple[str, str | None]]:
    """Groups consecutive characters sharing the same mathvariant."""
    runs: list[tuple[str, str | None]] = []
    for ch in text:
        base, variant = parse_math_char(ch)
        if runs and runs[-1][1] == variant:
            runs[-1] = (runs[-1][0] + base, variant)
        else:
            runs.append((base, variant))
    return runs

def local_name(tag: str) -> str:
    """Strips XML namespace prefix if present."""
    return etree.QName(tag).localname

def normalize_mathml_formatting(mathml_str: str) -> str:
    parser = etree.XMLParser(remove_blank_text=False)
    root = etree.fromstring(mathml_str.encode("utf-8"), parser)

    # Iterate over a static list because we may insert sibling elements
    for elem in list(root.iter()):
        tag = local_name(elem.tag)
        if tag not in TOKEN_TAGS_MATHML_TEXT or not elem.text:
            continue

        runs = group_runs(elem.text)
        existing_variant = elem.get("mathvariant")

        # Case 1: Entire node shares a single style (most common: <mi>𝐮</mi>, <mi>ℝ</mi>)
        if len(runs) == 1:
            text, variant = runs[0]
            elem.text = text
            if variant and not existing_variant:
                elem.set("mathvariant", variant)

        # Case 2: Mixed styles inside one node (e.g., <mi>𝐮x</mi> or <mtext>Vector 𝐮</mtext>)
        else:
            parent = elem.getparent()
            if parent is None:
                continue

            new_nodes = []
            # Update the original node with the first run
            first_text, first_variant = runs[0]
            elem.text = first_text
            if first_variant:
                elem.set("mathvariant", first_variant)
            elif existing_variant:
                elem.set("mathvariant", existing_variant)

            # Create sibling nodes for remaining runs
            for run_text, run_variant in runs:
                new_elem = etree.Element(elem.tag, attrib=dict(elem.attrib))
                new_elem.text = run_text
                if run_variant:
                    new_elem.set("mathvariant", run_variant)
                elif "mathvariant" in new_elem.attrib and not existing_variant:
                    del new_elem.attrib["mathvariant"]
                new_nodes.append(new_elem)

            qname = etree.QName(elem.tag)
            mrow_tag = f"{{{qname.namespace}}}mrow" if qname.namespace else "mrow"
            wrapper = etree.Element(mrow_tag)
            wrapper.extend(new_nodes)
            parent.replace(elem, wrapper)

    return etree.tostring(root, encoding="unicode")

def get_slt_str_from_mathml_str(mathml_string):
    mathml_string = normalize_mathml_formatting(mathml_string)
    return get_slt_from_mathml(mathml_string, ignore_formatting=False, unify_symbol_tags=True)

def get_slt_str_from_latex(latex_string):
    mathml_string = latex_to_mathml(latex_string)
    return get_slt_str_from_mathml_str(mathml_string)

def search_slt_in_doc_slt(query_slt_str, doc_slt_str, flexible_format = False):
    query_slt_pattern = MathSymbol.fromstring(query_slt_str).get_exact_search_pattern()
    matches_indices_list, _, style_differences_list = match_pattern_in_slt(query_slt_pattern, doc_slt_str, flexible_format=flexible_format)
    if flexible_format:
        exact_matches_indices_list = []
        format_suggestions_list = []
        for i, style_diff in enumerate(style_differences_list):
            if all(s[1]==s[2] for s in style_diff):
                exact_matches_indices_list.append(matches_indices_list[i])
            else:
                format_suggestions_list.append(style_diff)
        return exact_matches_indices_list, format_suggestions_list
    else:
        return matches_indices_list