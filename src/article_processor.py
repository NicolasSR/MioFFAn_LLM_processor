from pathlib import Path
import logging
from copy import deepcopy
import json
from typing import TypedDict
import re

from lxml import html

from src.lib.html_utils import parse_html, extract_and_substitute_mathml_elements, get_text_and_eq_per_dfs_elem
from src.lib.equation_utils import mathml_to_latex, get_slt_str_from_mathml_str, search_slt_in_doc_slt
from src.lib.chunking_strategies import chunk_by_section, chunk_by_length, ChunkDict

logger = logging.getLogger(__name__)


SECTION_CHUNK_FLAG = "section"
LENGTH_CHUNK_FLAG = "length"
CHUNK_STRATEGIES = (SECTION_CHUNK_FLAG, LENGTH_CHUNK_FLAG)

class EquationDict(TypedDict):
    mathml_str: str
    latex_str: str
    slt_str: str

class ExtractDict(TypedDict):
    dfs_indices_list: list[int]         # list of DFS indices of the elements included in the extract
    inline_math_ids: list[str]          # list of ids for the inline math included in the chunks
    display_math_ids: list[str]         # list of ids for the display math included in the chunks
    text: str                           # plain text, stating formulas in latex

class ArticleProcessor():
    """Class that will hold the article html tree during runtime.
    It handles equation extraction, chunking, format conversion to
    LaTeX or plain text, among other utilities.
    """

    mathvariant_flags_dict = {
        'b': 'bold',
        'd': 'double-struck',
        'f': 'fraktur'
    }
    
    def __init__(self, article_path: Path):
        with open(article_path, encoding="utf-8") as f:
            html_str = f.read()
        
        complete_body_tree = parse_html(html_str)

        display_mathml_dict, inline_mathml_dict, self.mathless_html = extract_and_substitute_mathml_elements(complete_body_tree)
        logger.info("Processed article HTML to extract math expressions.")

        self.display_math_dict = { math_id: EquationDict(
            mathml_str = mathml_str,
            latex_str = mathml_to_latex(mathml_str),
            slt_str = get_slt_str_from_mathml_str(mathml_str))
            for math_id, mathml_str in display_mathml_dict.items()
        }
        self.inline_math_dict = { math_id: EquationDict(
            mathml_str = mathml_str,
            latex_str = mathml_to_latex(mathml_str),
            slt_str = get_slt_str_from_mathml_str(mathml_str))
            for math_id, mathml_str in inline_mathml_dict.items()
        }

        logger.info("Finished converting math expressions to LaTeX.")

        html_with_latex = self.get_html_with_latex()
        self.text_and_eq_per_dfs_elem = get_text_and_eq_per_dfs_elem(html_with_latex)

        self.chunks: list[ChunkDict] = []  # Will be populated by chunking methods
        self.eoi: ExtractDict | None = None  # Extract of interest. Will be populated by create_extract method
    
    def get_html_with_latex(self):
        tree = deepcopy(self.mathless_html)

        # Get element position for each equation id
        id_to_element_index: dict[str, int] = {}
        all_elements = list(tree.iter())
        for i, el in enumerate(all_elements):
            eq_id = el.get("id", "")
            if eq_id:
                id_to_element_index[eq_id] = i

        # Replace placeholder text with the latex string (preserve tail)
        total_math_dict = {**self.display_math_dict, **self.inline_math_dict}
        for eq_id, eq_data in total_math_dict.items():
            latex_str = eq_data["latex_str"]
            idx = id_to_element_index.get(eq_id)
            if idx is not None:
                el = all_elements[idx]
                if el.text:
                    el.text = latex_str
                if el.tail:
                    # Tail belongs to the next sibling — leave as-is
                    pass

        return tree

    def chunk_article(self, **kwargs):
        if self.chunks:
            logger.warning("Article has already been chunked. Overwriting existing chunks.")

        strategy = kwargs["name"]

        if strategy == SECTION_CHUNK_FLAG:
            # Get HTML with injected LaTeX
            latex_html_tree = self.get_html_with_latex()
            self.chunks = chunk_by_section(latex_html_tree, self.text_and_eq_per_dfs_elem)
        elif strategy == LENGTH_CHUNK_FLAG:
            self.chunks = chunk_by_length(self.text_and_eq_per_dfs_elem, kwargs["window"], kwargs["overlap"])
        else:
            raise ValueError(
                f"Unrecognized chunking strategy {strategy!r}. "
                f"Expected one of: {', '.join(CHUNK_STRATEGIES)!r}."
            )

        logger.info(f"Chunked article by strategy {strategy!r}. Total chunks created: {len(self.chunks)}.")

    def get_inline_math_ids(self):
        return self.inline_math_dict.keys()

    def get_display_math_ids(self):
        return self.display_math_dict.keys()

    def get_chunks_ids_and_content(self):
        out = []
        for i, chunk in enumerate(self.chunks):
            out.append((str(i),deepcopy(chunk)))
        return out

    def create_extract(self, extract_path: Path):
        """Create an ExtractDict object based on the JSON information within extract_path and the current article"""
        
        if self.eoi is not None:
            logger.warning("Extract of interest has already been created. Overwriting existing extract.")
        
        with open(extract_path, "r") as f:
            extract_json = json.load(f)
        ordered_parts = extract_json.get("ordered_parts", [])
        extract_dict: ExtractDict = {
            "dfs_indices_list": [],
            "inline_math_ids": [],
            "display_math_ids": [],
            "text": ""
        }

        # We get the DFS indices based on the self.mathless_html tree (which should give the same result as with the latex-injected tree (CHECK)))
        for part in ordered_parts:
            start_id = part["start"]["id"]
            start_tag = part["start"]["tag"]
            end_id = part["end"]["id"]
            end_tag = part["end"]["tag"]
            # Find the corresponding elements in the mathless_html tree
            start_el = self.mathless_html.xpath(f"//{start_tag}[@id='{start_id}']")
            end_el = self.mathless_html.xpath(f"//{end_tag}[@id='{end_id}']")
            if not start_el or not end_el:
                logger.warning(f"Could not find start or end element for part: {part}. Skipping.")
                continue
            start_el = start_el[0]
            end_el = end_el[0]
            # Get last children of end_el to find the correct end index
            while len(end_el) > 0:
                end_el = end_el[-1]
            # Get the DFS indices of these elements
            all_elements = list(self.mathless_html.iter())
            start_idx = all_elements.index(start_el)
            end_idx = all_elements.index(end_el)
            for idx in range(start_idx, end_idx + 1):
                extract_dict["dfs_indices_list"].append(idx)
                text_and_eq = self.text_and_eq_per_dfs_elem[idx]
                text = text_and_eq["text"]
                if text_and_eq["display_math_id"] is not None:
                    extract_dict["display_math_ids"].append(text_and_eq["display_math_id"])
                    # text = text.encode("unicode-escape").decode("utf-8")   # Not sure if I should provide it as unicode-escape
                elif text_and_eq["inline_math_id"] is not None:
                    extract_dict["inline_math_ids"].append(text_and_eq["inline_math_id"])
                    # text = text.encode("unicode-escape").decode("utf-8")
                extract_dict["text"] += text
            extract_dict["text"] += "\n"  # Add a newline after each part for readability

        self.eoi = extract_dict

    def get_extract_id_chunks_and_content(self):
        chunk_ids = self.get_chunk_idxs_for_extract()
        return ("eoi", chunk_ids, deepcopy(self.eoi))

    def get_chunk_idxs_for_extract(self, extract: ExtractDict | None = None):
        """Get the chunks that correspond to the given extract of interest."""
        if not self.chunks:
            logger.warning("Article has not been chunked yet. Returning empty list.")
            return []
        if extract is None:
            if self.eoi is None:
                logger.warning("No extract of interest has been created. Returning empty list.")
                return []
            extract = self.eoi

        extract_dfs_indices = set(extract["dfs_indices_list"])
        relevant_chunks = []
        for idx, chunk in enumerate(self.chunks):
            chunk_dfs_indices = set(range(chunk["init_html_dfs_idx"], chunk["end_html_dfs_idx"] + 1))
            if extract_dfs_indices.intersection(chunk_dfs_indices):
                relevant_chunks.append(str(idx))

        return relevant_chunks

    def get_extract_id(self, extract: ExtractDict | None = None):
        if extract is not None:
            logger.warning("No other extract than the eoi is implemented yet. Ignoring input and returning id of eoi.")
        
        return "eoi"

    def get_extract_text(self, extract: ExtractDict | None = None):
        if extract is None:
            if self.eoi is None:
                logger.warning("No extract of interest has been created. Returning empty string.")
                return ""
            extract = self.eoi

        return extract["text"]

    def get_chunk_text_without_math(self, chunk_id: str):
        chunk_info = self.chunks[chunk_id]

        text = ""
        for text_and_eq in self.text_and_eq_per_dfs_elem[chunk_info["init_html_dfs_idx"]:chunk_info["end_html_dfs_idx"]+1]:
            display_math_ids = text_and_eq["display_math_id"]
            inline_math_ids = text_and_eq["inline_math_id"]
            if display_math_ids is None and inline_math_ids is None:
                text += text_and_eq["text"]
        return text

    def get_chunk_text_latex_and_html_ids_by_sentence(self, chunk_id: str):
        chunk_info = self.chunks[chunk_id]
        sentence_list = []
        current_sentence = ""
        max_len = 500  # Maximum length of a sentence before splitting into multiple sentences
        overlap = 100  # Overlap length for splitting sentences
        current_html_ids_list = []
        for text_and_eq in self.text_and_eq_per_dfs_elem[chunk_info["init_html_dfs_idx"]:chunk_info["end_html_dfs_idx"]+1]:
            text = text_and_eq["text"]
            if not text.strip():
                continue  # Skip empty text
            html_id = text_and_eq["html_id"]
            sentences = re.split(r'(?<=[.!?]) +', text)
            for sentence_idx, sentence in enumerate(sentences):
                full_html_id = html_id+':'+str(sentence_idx)
                current_sentence += sentence
                current_html_ids_list.append(full_html_id)
                if not sentence.endswith(('.', '!', '?')):
                    continue
                if len(current_sentence) > max_len:
                    # Divide the sentence into multiple sentences if it exceeds the maximum length
                    init_idx = 0
                    while len(current_sentence[init_idx:]) > max_len:
                        sub_sentence = current_sentence[init_idx:init_idx + max_len].strip()
                        sentence_list.append({
                            "text": sub_sentence,
                            "html_ids": "|".join(current_html_ids_list),
                        })
                        init_idx += max_len - overlap
                    sub_sentence = current_sentence[-max_len:].strip()
                    sentence_list.append({
                        "text": sub_sentence,
                        "html_ids": "|".join(current_html_ids_list),
                    })
                else:
                    sentence_list.append({
                        "text": current_sentence.strip(),
                        "html_ids": "|".join(current_html_ids_list)
                    })
                current_sentence = ""
                current_html_ids_list = []
        if current_sentence:
            sentence_list.append({
                "text": current_sentence.strip(),
                "html_ids": "|".join(current_html_ids_list)
            })

        return sentence_list

    def get_chunk_text_and_latex_by_html_element_window(self, chunk_id: str):
        chunk_info = self.chunks[chunk_id]
        content_windows_info_list = []

        chunk_dfs_elem_info_list = self.text_and_eq_per_dfs_elem[chunk_info["init_html_dfs_idx"]:chunk_info["end_html_dfs_idx"]+1]

        window_max_len = 200
        target_overlap = 40

        offset = 0
        end = offset
        n = len(chunk_dfs_elem_info_list)
        window_idx = 0
    
        while end < n:
            # Forward scan to find chunk limits
            cum = 0
            end = offset
            next_start = None
    
            while end < n:

                current_text = chunk_dfs_elem_info_list[end]["text"]
                current_text_len = len(current_text.replace(" ",""))
    
                if cum + current_text_len > window_max_len:
                    break
    
                if next_start is None and cum + current_text_len >= window_max_len-target_overlap:
                    # Get starting point for next chunk based on overlap
                    next_start = end+1
                # Advance counters for total length count and chunk end
                cum += current_text_len
                end += 1
                
            if end == offset:
                # Even a single element exceeds the window
                # Emit one-element window anyways and no overlap for previous and next windows.
                logger.warning(f"Window {window_idx} surpasses window ({window_max_len}). Chunk length: {current_text_len}.")
                end += 1
    
            if next_start is None:
                next_start = end
    
            window_elements_data = chunk_dfs_elem_info_list[offset:end]
    
            # Build text (concat of text content) ---
            window_text = ""
            window_html_ids = []
            for el in window_elements_data:
                window_text += el["text"]
                window_html_ids.append(el["html_id"])

            content_windows_info_list.append({
                "text": window_text,
                "html_ids": "|".join(window_html_ids)
            })
    
            offset = next_start
            window_idx += 1
    
        return content_windows_info_list

    def get_text_in_html_indexes_batch(self, html_ids_batch: list[str]):

        # To be more efficient, we make a html_id to dfs index dictionary first
        html_id_to_dfs_index = {elem["html_id"]: i for i, elem in enumerate(self.text_and_eq_per_dfs_elem)}
        
        texts_list = []
        for html_ids in html_ids_batch:
            texts_list.append("")
            for html_id_and_sentence_idx in html_ids.split("|"):
                html_id, sentence_idx = html_id_and_sentence_idx.split(":")
                if html_id in html_id_to_dfs_index:
                    full_elem_text = self.text_and_eq_per_dfs_elem[html_id_to_dfs_index[html_id]]["text"]
                    texts_list[-1] += re.split(r'(?<=[.!?]) +', full_elem_text)[int(sentence_idx)]
        return texts_list

    def get_extract_text_without_math(self, extract: ExtractDict | None = None):
        if extract is None:
            if self.eoi is None:
                logger.warning("No extract of interest has been created. Returning empty string.")
                return ""
            extract = self.eoi

        text = ""
        for idx in self.eoi["dfs_indices_list"]:
            text_and_eq = self.text_and_eq_per_dfs_elem[idx]
            display_math_ids = text_and_eq["display_math_id"]
            inline_math_ids = text_and_eq["inline_math_id"]
            if display_math_ids is None and inline_math_ids is None:
                text += text_and_eq["text"]
        return text

    def find_slt_in_extract(self, slt_str: str, extract: ExtractDict | None = None):

        
        
        def _turn_style_diff_into_string(style_diff_list):
            symbol_style_diff_str = []
            for diff in style_diff_list:
                if diff[1] != diff[2]:
                    symbol = diff[0]
                    if symbol[1]=='!':
                        symbol = symbol[2:]
                    style_orig = []
                    for c in diff[1]:
                        style_orig.append(self.mathvariant_flags_dict[c])
                    if not style_orig:
                        style_orig = ['normal']
                    style_found = []
                    for c in diff[2]:
                        style_found.append(self.mathvariant_flags_dict[c])
                    if not style_found:
                        style_found = ['normal']
                    symbol_style_diff_str.append(f"Change {symbol} from {'-'.join(style_orig)} to {'-'.join(style_found)}")
            return " & ".join(symbol_style_diff_str)

        if extract is None:
            if self.eoi is None:
                logger.warning("No extract of interest has been created. Returning empty string.")
                return ""
            extract = self.eoi

        logger.info(f"Searching for SLT {slt_str} in extract.")
        exact_matched_targets = {
            "display_math": [],
            "inline_math": []
        }
        format_suggestions = set()
        for id in self.eoi["display_math_ids"]:
            exact_matches_list, format_suggestions = search_slt_in_doc_slt(slt_str, self.display_math_dict[id]["slt_str"],flexible_format=True)
            if exact_matches_list:
                exact_matched_targets["display_math"].append(id)
            elif format_suggestions:
                for style_diff in format_suggestions:
                    format_suggestions.add(_turn_style_diff_into_string(style_diff))

        for id in self.eoi["inline_math_ids"]:
            exact_matches_list, format_suggestions = search_slt_in_doc_slt(slt_str, self.inline_math_dict[id]["slt_str"],flexible_format=True)
            if exact_matches_list:
                exact_matched_targets["inline_math"].append(id)
            elif format_suggestions:
                for style_diff in format_suggestions:
                    format_suggestions.add(_turn_style_diff_into_string(style_diff))

        return exact_matched_targets, format_suggestions

    def find_str_in_extract(self, query_str: str, extract: ExtractDict | None = None):
        if extract is None:
            if self.eoi is None:
                logger.warning("No extract of interest has been created. Returning empty string.")
                return ""
            extract = self.eoi

        logger.info(f"Searching for string {query_str} in extract.")

        extract_text_only = self.get_extract_text_without_math(extract)
        match_index = extract_text_only.find(query_str)
        return match_index!=-1, set()

    def find_str_in_chunk(self, query_str: str, chunk_id: str):

        logger.info(f"Searching for string {query_str} in chunk {chunk_id}.")

        chunk_text_only = self.get_chunk_text_without_math(chunk_id)
        match_index = chunk_text_only.find(query_str)
        return match_index!=-1

    def write_chunks_to_file(self, output_path: Path):
        """Write the chunks to a text file for inspection."""
        out = ""
        for chunk in self.chunks:
            out += chunk["text"]
            out += "\n"
            out += str(chunk["init_html_dfs_idx"])
            out += "\n"
            out += str(chunk["end_html_dfs_idx"])
            out += "\n"
            out += str(chunk["display_math_ids"])
            out += "\n"
            out += str(chunk["inline_math_ids"])
            out += "\n"
            out += str(chunk["misc"])
            out += "\n=====================================================================\n"
        with open(output_path, "w") as f:
            f.write(out)

    def write_extract_to_file(self, output_path: Path):
        """Write the extract of interest to a text file for inspection."""
        if self.eoi is None:
            logger.warning("No extract of interest has been created. Nothing to write.")
            return
        out = ""
        out += "DFS indices list:\n"
        out += str(self.eoi["dfs_indices_list"])
        out += "\n\nExtracted text:\n"
        out += self.eoi["text"]
        out += "\n\nDisplay math IDs:\n"
        out += str(self.eoi["display_math_ids"])
        out += "\n\nInline math IDs:\n"
        out += str(self.eoi["inline_math_ids"])
        with open(output_path, "w") as f:
            f.write(out)