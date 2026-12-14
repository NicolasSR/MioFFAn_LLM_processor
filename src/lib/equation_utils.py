import logging
import unicodedata
import re
from collections import defaultdict
from itertools import combinations
from copy import deepcopy
from typing import TypedDict

import pypandoc
from lxml import etree

from tangent_l.convert import get_slt_from_mathml
from tangent_l.matching import (
    match_pattern_in_slt,
    get_path_to_match,
    get_submathsymbol_by_path,
    segment_doc_slt_with_query_slts_list
)
from tangent_l.mathsymbol import MathSymbol, short_pos_dict
from tangent_l.mathml_macros import apply_single_macro_in_mathml, apply_all_macros_in_mathml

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

def get_slt_from_mathml_str(mathml_string, output_pmml=False):
    mathml_string = normalize_mathml_formatting(mathml_string)
    return get_slt_from_mathml(mathml_string, as_string=False, ignore_formatting=False, unify_symbol_tags=True, output_pmml=output_pmml)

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

# def get_mathml_ids_of_slt_in_mathml_str(query_slt_str, mathml_string):
#     mathml_string = normalize_mathml_formatting(mathml_string)
#     formula_slt = get_slt_from_mathml(mathml_string, as_string=False, ignore_formatting=False, unify_symbol_tags=True)
#     formula_slt_str = formula_slt.tostring()
#     matches_indices_list = search_slt_in_doc_slt(query_slt_str, formula_slt_str)
#     mathml_ids_all_matches = []
#     for match_indices in matches_indices_list:
#         path, num_siblings = get_path_to_match(match_indices, formula_slt_str)
#         match_mathsymbol = get_submathsymbol_by_path(path, formula_slt)
#         mathml_ids = [match_mathsymbol.mathml[0].attrib.get('id', 'no_id')]
#         if num_siblings > 0:
#             for i in range(num_siblings):
#                 match_mathsymbol = match_mathsymbol.next
#                 mathml_ids.append(match_mathsymbol.mathml[0].attrib.get('id', 'no_id'))
#         mathml_ids_all_matches.append(mathml_ids)
#     return mathml_ids_all_matches

def segment_doc_slt(query_slts_strs_list, doc_slt):
    segment_doc_slt_with_query_slts_list(query_slts_strs_list,doc_slt)

# def get_overlapping_cases_in_segmented_doc_slt(doc_slt)
#     segment_doc_slt_with_query_slts_list

def find_segmentation_overlaps_with_same_query_slt(segmented_doc_slt_str: str) -> list[list[str]]:
    pattern = r"::(\d+\.\d+\.\d+(?::\d+\.\d+\.\d+)+)::"
    unique_groups: set[tuple[str, ...]] = set()

    for block in re.findall(pattern, segmented_doc_slt_str):
        groups = defaultdict(set)
        for triplet in block.split(":"):
            first, second, _ = triplet.split(".")
            groups[first].add(f"{first}.{second}")

        for prefixes in groups.values():
            if len(prefixes) >= 2:
                # Sort numerically so '4.2' comes before '4.10'
                ordered = tuple(
                    sorted(prefixes, key=lambda x: tuple(map(int, x.split("."))))
                )
                # unique_groups.add(ordered)
                unique_groups.update(combinations(ordered, 2))

    return [list(group) for group in sorted(unique_groups)]

def find_segmentation_overlaps_with_different_query_slts(segmented_doc_slt_str):
    pattern = r"::(\d+\.\d+\.\d+(?::\d+\.\d+\.\d+)+)::"
    unique_groups: set[tuple[str, ...]] = set()

    for block in re.findall(pattern, segmented_doc_slt_str):
        prefixes = {
            ".".join(triplet.split(".")[:2])
            for triplet in block.split(":")
        }

        if len(prefixes) >= 2:
            ordered = tuple(
                sorted(prefixes, key=lambda x: tuple(map(int, x.split("."))))
            )
            unique_groups.update(combinations(ordered, 2))

    return [
        list(group)
        for group in sorted(
            unique_groups,
            key=lambda g: [tuple(map(int, x.split("."))) for x in g],
        )
    ]

def apply_single_macro_in_mathml_str(macro_id, doc_slt, doc_mathml_str):
    return apply_single_macro_in_mathml(macro_id, doc_slt, doc_mathml_str)

def apply_all_macros_in_mathml_str(doc_slt, doc_mathml_str, macros_to_ignore = None):
    mathml_str_with_macros, conflicted_macro_ids = apply_all_macros_in_mathml(doc_slt, doc_mathml_str, macros_to_ignore)
    if conflicted_macro_ids:
        logger.warning(f'Conflicted macro IDs: {str(conflicted_macro_ids)}. When trying to apply macros onto {doc_slt.tostring()}')
    return mathml_str_with_macros

def get_macro_ids_to_mathml_ids_from_segmented_mathml(segmented_mathml_str):
    root = etree.fromstring(segmented_mathml_str)
    macro_pattern = re.compile(r"::Macro:([^:]+)::")
    
    results = {
        match.group(1): elem.get("id")
        for elem in root.iter()
        if elem.text and (match := macro_pattern.search(elem.text))
    }
    return results

def get_fragment_of_mathml_based_on_mathml_ids(mathml_ids_list, doc_mathm_str):
    root = etree.fromstring(doc_mathm_str)
    if len(mathml_ids_list) == 1:
        matches = root.xpath('//*[@id=$target_id]', target_id=mathml_ids_list[0])
        if len(matches) >= 1:
            if len(matches) > 1:
                logger.error(f"Multiple MathML elements had ID: {mathml_ids_list[0]}. Using only first occurrence.")
            elem = matches[0]
            new_math = etree.Element("math")
            new_math.append(deepcopy(elem))
            return etree.tostring(new_math, encoding="unicode")
        else:
            logger.error(f"No MathML element had ID {mathml_ids_list[0]}.")
            return None
    else:
        id_set = set(mathml_ids_list)
        targets = [elem for elem in root.iter() if elem.get("id") in id_set]

        if len(targets) <= 1:
            elem_list = targets
        else:
            # Build root-to-element paths for every target
            paths = [list(elem.iterancestors())[::-1] + [elem] for elem in targets]

            # Find the deepest node shared by all paths (the LCA)
            lca_depth = 0
            for level in zip(*paths):
                if all(node == level[0] for node in level):
                    lca_depth += 1
                else:
                    break
            lca_depth -= 1
            lca = paths[0][lca_depth]

            # Case 1: One of the target IDs already encompasses all the others
            if lca in targets:
                elem_list = [lca]

            # Case 2: Return the contiguous slice of LCA's children spanning all targets
            children = list(lca)
            indices = [lca.index(path[lca_depth + 1]) for path in paths]
            elem_list =  children[min(indices) : max(indices) + 1]

        new_math = etree.Element("math")
        mrow = etree.SubElement(new_math, "mrow")

        for elem in elem_list:
            mrow.append(deepcopy(elem))

        return etree.tostring(new_math, encoding="unicode")

    