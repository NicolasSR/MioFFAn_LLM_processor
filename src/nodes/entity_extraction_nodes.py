import logging
import re
from itertools import combinations, product

from langgraph.runtime import Runtime
# from langchain_core.runnables.config import RunnableConfig
from pydantic import BaseModel, Field

from src.graph_state import GraphState, GraphContext
import src.lib.knowledge_base_api as kb_api
from src.lib.generic_utils import get_hasse_diagram_for_lists_content
from src.lib.pydantic_models import (
    Mathematical_entites_list,
    Written_representation,
    Mathematical_property,
    Written_representation
)
from src.lib.equation_utils import (
    mathml_to_latex,
    get_slt_str_from_latex,
    get_slt_str_from_mathml_str,
    get_slt_from_mathml_str,
    search_slt_in_doc_slt,
    segment_doc_slt,
    find_segmentation_overlaps_with_same_query_slt,
    find_segmentation_overlaps_with_different_query_slts,
    apply_single_macro_in_mathml_str,
    apply_all_macros_in_mathml_str,
    get_macro_ids_to_mathml_ids_from_segmented_mathml,
    get_fragment_of_mathml_based_on_mathml_ids
)

logger = logging.getLogger(__name__)

def ner_on_extract_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Perform Named Entity Recognition on the given extract."""

    logger.info("ENTERED 'NER on extract' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    extract = article_processor.get_extract_text()

    system_query=f"""
You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
You are given some paragraphs from a scientific paper, with some mathematical formulation.
Your task is to perform named entity recognition on the different individual mathematical entities present within the given text.
For each entity, collect its written representations (whether in plain text or LaTeX of both) and its properties, specifying if the property is explicitly stated within the text.
Be very careful about marking properties as confirmed. Only do it if the information is explicitly stated or can be directly inferred from explicitly stated facts.
If the entity is a common operator using standard notation, mark it as a standard operator.
"""
    
    user_query=f"""
Equation and surrounding text: {extract}
"""

    messages = [
        ("system", system_query),
        ("user", user_query)
    ]

    response = llm_api.invoke_client("non_thinking", messages, response_format=Mathematical_entites_list)

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    extract_id = article_processor.get_extract_id()
    extract_uri = kb_api.get_object_uri_by_index_id(kb, extract_id, "Extract")

    kb_api.add_entities_from_mathematical_entities_list(kb, response.mathematical_entities_list, extract_uri)

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    
    return state

def deduplicate_entities_from_extract_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Remove duplicates from the entities extracted from the extract."""
    
    logger.info("ENTERED 'deduplicate_entities_from_extract_node' node")

    last_node_status = state["last_node_status"]
    if "last_node" in last_node_status and last_node_status["last_node"] == "deduplicate_entities_from_extract_node":
        rerun_count = last_node_status.get("rerun_count", 0)
    else:
        rerun_count = 0

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    repeated_entities = kb_api.get_entities_with_same_representation(kb)

    extract = article_processor.get_extract_text()

    rerun_count += 1
    state["last_node_status"] = {
        "last_node": "deduplicate_entities_from_extract_node",
        "rerun_count": rerun_count,
        "should_rerun": False
    }

    for repr_uri, entities_uri_list in repeated_entities.items():

        logger.info(f"Comparing entities with common representation:  {kb_api.get_representation_str_and_type(kb, repr_uri)}.")
        
        extra_reprs_dict = {}
        for entity_uri in entities_uri_list:
            extra_reprs = [r for l in kb_api.get_representations_of_object(kb, entity_uri).values() for r in l]
            extra_reprs.remove(repr_uri)
            extra_reprs_dict[entity_uri] = extra_reprs
            
        zero_prop_entities = []
        nonzero_prop_entities = []
        entity_property_enunciates_dict = {}
        for entity_uri in entities_uri_list:
            properties_dict = kb_api.get_properties_of_object(kb, entity_uri)
            if properties_dict:
                nonzero_prop_entities.append(entity_uri)
                entity_property_enunciates_dict[entity_uri] = [prop_enunciate for prop_enunciate in properties_dict.values()]
                logger.info(f" - {', '.join(extra_reprs_dict[entity_uri])}. | Has properties")
            else:
                zero_prop_entities.append(entity_uri)
                logger.info(f" - {', '.join(extra_reprs_dict[entity_uri])}.")

        if not zero_prop_entities:
            # We have no way of deterministically comparing properties. So if all conflicting entities have properties assigned, we will assume that they are independent entities.
            logger.info("All conflicting entities have properties, therefore they are maintained.")
            continue

        conflicting_entities_dict = {}
        for entity_uri in zero_prop_entities:
            conflicting_entities_dict[entity_uri] = extra_reprs_dict[entity_uri]
        for i, entity_uri in enumerate(nonzero_prop_entities):
            # As we cannot deterministically compare whether properties are equal, we will mark every entity with properties as relevant by adding a unique item in its dict list.
            conflicting_entities_dict[entity_uri] = extra_reprs_dict[entity_uri] + [i]

        # We use a hesse diagram with the contents within conflicting_entities_dict to get the elements that are relevant to add in our prompt
        extra_reprs_hasse_diagram = get_hasse_diagram_for_lists_content(conflicting_entities_dict)
        leaf_entities = [node for node in conflicting_entities_dict.keys() if not extra_reprs_hasse_diagram["children_dict"].get(node)]

        # If there is only one leaf, it means that all proposed entities have the same representations (or subsets of other ones') and at most one of them has properties.
        # So we just conserve the leaf (the one with most representations and possibly properties) and remove the rest.
        if len(leaf_entities) == 1:
            logger.info("Keeping only the most informative entity.")
            for old_entity_uri in conflicting_entities_dict.keys():
                if old_entity_uri != leaf_entities[0]:
                    kb_api.remove_object_from_kb(old_entity_uri, kb)

        # Check whether any leaf entity has zero properties. If so, resolve conflict. Otherwise, just remove all the entities without properties.
        elif any([leaf in zero_prop_entities for leaf in leaf_entities]):
            logger.info("Solving conflict via LLM.")
            common_repr_str, common_repr_type = kb_api.get_representation_str_and_type(kb, repr_uri)
            common_repr_str = f"{common_repr_str} ({common_repr_type})"
            reprs_and_props_lists_for_query = ""
            for leaf_entity_uri in leaf_entities:
                reprs_and_props_lists_for_query += f"\n    - Representations: {common_repr_str}"
                for repr_uri in extra_reprs_dict[leaf_entity_uri]:
                    repr_str, repr_type = kb_api.get_representation_str_and_type(kb, repr_uri)
                    reprs_and_props_lists_for_query += f", {repr_str} ({repr_type})"
                reprs_and_props_lists_for_query += f"\n      Properties:"
                if leaf_entity_uri in entity_property_enunciates_dict:
                    for prop_enunciate in entity_property_enunciates_dict[leaf_entity_uri]:
                        reprs_and_props_lists_for_query += f"\n        + {prop_enunciate}"
                else:
                    reprs_and_props_lists_for_query += " None"

            messages = [
                ("system", system_query),
                ("user", user_query)
            ]

            system_query=f"""
            You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
            You are given some paragraphs from a scientific paper, with some mathematical formulation.
            Some mathematical entities have been extracted from the given text. Multiple entities have been proposed with or without properties and with at least one common written representation.
            Your task is to study this list of conflicting entities and create a new list that eliminates duplicates.
            If multiple entities with a representation in common should really exist, differentiate them via their properties.
            """
                                
            user_query=f"""
            Equation and surrounding text: {extract}
            
            Conflicting entities:{reprs_and_props_lists_for_query}
            
            Resolved entity or entities:
            """

            print(user_query)

            response = llm_api.invoke_client("non_thinking", messages, response_format=Mathematical_entites_list)

            print(response)
            
            for old_entity_uri in conflicting_entities_dict.keys():
                kb_api.remove_object_from_kb(old_entity_uri, kb)

            logger.info("Removed all old entities.")

            extract_id = article_processor.get_extract_id()
            extract_uri = kb_api.get_object_uri_by_index_id(kb, extract_id, "Extract")

            kb_api.add_entities_from_mathematical_entities_list(kb, response.mathematical_entities_list, extract_uri)

        else:
            logger.info("Removed entities without properties.")
            for zero_prop_entity_uri in zero_prop_entities:
                kb_api.remove_object_from_kb(zero_prop_entity_uri, kb)

        should_rerun = rerun_count <= 10*len(repeated_entities.keys())
        state["last_node_status"]["should_rerun"] = should_rerun

        if should_rerun:
            logger.info(f"Node needs re-running.")
        break

    kb_api.remove_orphan_representations_and_properties(kb)

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    
    return state

def get_missing_slts_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Assigns SLTs to Mathematical_representation instances missing this field."""
    
    logger.info("ENTERED 'get_missing_slts' node")

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])
    
    repr_dict = kb_api.get_mathematical_representations_without_slt(kb)

    for repr_uri, repr_info in repr_dict.items():
        if repr_info["type"] == "latex":
            slt_str = get_slt_str_from_latex(repr_info["str"])
        elif repr_info["type"] == "mathml":
            slt_str = get_slt_str_from_mathml_str(repr_info["str"])
        else:
            logger.warning(f"Type unknown for representation {repr_info}. Could not create SLT")
            continue
        kb_api.add_data_property_to_kb(repr_uri, "representation_slt", slt_str, kb)
        logger.info(f"Created SLT '{slt_str}' for representation '{repr_info['str']}'")

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    
    return state

def ensure_findable_representations_on_extract_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Ensures that proposed written representations are findable within the extract."""

    last_node_status = state["last_node_status"]
    if "last_node" in last_node_status and last_node_status["last_node"] == "ensure_findable_representations_on_extract_node":
        rerun_count = last_node_status.get("rerun_count", 0)
    else:
        rerun_count = 0

    logger.info("ENTERED 'ensure findable representations on extract' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    extract_id = article_processor.get_extract_id()
    extract_uri = kb_api.get_object_uri_by_index_id(kb, extract_id, "Extract")
    total_unfound_reprs_dict = kb_api.get_unfound_entity_representations(kb, subdocument_part_uri=extract_uri)

    rerun_count += 1
    state["last_node_status"] = {
        "last_node": "ensure_findable_representations_on_extract_node",
        "rerun_count": rerun_count,
        "should_rerun": False
    }

    if not total_unfound_reprs_dict:
        # All symbols are already findable in the extract, 
        return state

    
    repr_suggestions_dict = {}
    for entity_uri, unfound_repr_uris_for_entity_dict in total_unfound_reprs_dict.items():

        mathematical_reprs_list = unfound_repr_uris_for_entity_dict["Mathematical_representation"]
        for repr_uri in mathematical_reprs_list:
            repr_slt = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")[0])
            exact_match_locations, format_suggestions = article_processor.find_slt_in_extract(repr_slt)
            for id in exact_match_locations["display_math"]:
                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, id, "Display_math")
                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Display_math with index_id {id}")
            for id in exact_match_locations["inline_math"]:
                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, id, "Inline_math")
                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Inline_math with index_id {id}")
            if format_suggestions:
                repr_suggestions_dict[repr_uri] = format_suggestions

        text_reprs_list = unfound_repr_uris_for_entity_dict["Text_representation"]
        for repr_uri in text_reprs_list:
            repr_str = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0])
            exact_match, format_suggestions = article_processor.find_str_in_extract(repr_str)
            if exact_match:
                kb_api.add_object_property_to_kb(repr_uri, "found_in", extract_uri, kb)
                logging.info(f"Added found_in property for Text_representation with string {repr_str} towards Extract with index_id {article_processor.get_extract_id()}")
            if format_suggestions:
                repr_suggestions_dict[repr_uri] = format_suggestions

        written_reprs_list = unfound_repr_uris_for_entity_dict["Written_representation"]
        for written_repr_uri in written_reprs_list:
            written_repr_str = kb_api.get_data_property_of_object(kb, written_repr_uri, "representation_str")[0]
            written_repr_type = kb_api.get_data_property_of_object(kb, written_repr_uri, "representation_type")[0]
            repr_suggestions_dict[repr_uri] = set(["Invalid representation type. Try 'text', 'latex' or 'mathml'."])
            logger.warning(f"Pure Written_representation found: '{written_repr_str}' ({written_repr_type}). Should be categorized in a representation subclass.")
        

    # Check again for unfound representations. We will try to replace them for representations matching the text
    total_unfound_reprs_dict = kb_api.get_unfound_entity_representations(kb, subdocument_part_uri=extract_uri)

    if total_unfound_reprs_dict:

        state["last_node_status"]["should_rerun"] = rerun_count <= 10

        total_found_reprs_dict = kb_api.get_found_entity_representations(kb, subdocument_part_uri=extract_uri)

        system_query=f"""
    You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
    You are given some paragraphs from a scientific paper, with some mathematical formulation.
    You are also given information about a mathematical entity extracted from this text.
    The information includes written representations (and whether they are 'text', 'latex' or 'mathml') that represent it and were already confirmed, and also includes different mathematical properties related to it.
    Finally, you are given, one by one, other representations that were proposed but not found. They may come with some suggestion on how to change them.
    For each one, try to propose an alternative string that is found in a literal way within the paragraphs. If you can't find an appropriate alternative, set the 'appears_literally_in_text' variable as False.
    """
        base_user_query=f"""
    Paragraphs: {article_processor.get_extract_text()}
    """

        for entity_uri, unfound_repr_uris_for_entity_dict in total_unfound_reprs_dict.items():
            unfound_repr_uris_for_entity_list = [item for sublist in unfound_repr_uris_for_entity_dict.values() for item in sublist]
            unfound_reprs_str = ""
            for i, repr_uri in enumerate(unfound_repr_uris_for_entity_list):
                repr_str = kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]
                repr_type = kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]
                unfound_reprs_str += f"        {i}. {repr_str} ({repr_type})."
                suggestions = repr_suggestions_dict.get(repr_uri,[])
                if suggestions:
                    unfound_reprs_str += " Suggestions: " + ". ".join(suggestions)
                unfound_reprs_str += "\n"

            found_repr_uris_for_entity_dict = total_found_reprs_dict.get(entity_uri,{})
            found_repr_uris_for_entity_list = [item for sublist in found_repr_uris_for_entity_dict.values() for item in sublist]
            found_reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in found_repr_uris_for_entity_list])

            entity_property_enunciates = kb_api.get_property_enunciates_of_math_entity(kb, entity_uri)
            properties_str = "\n            + ".join(entity_property_enunciates)

            user_query = base_user_query + f"""
    Mathematical entity information:
        - Found representations: {found_reprs_str}
        - Properties:
            + {properties_str}
            
    Unfound representations:
{unfound_reprs_str}

    Resolution of each representation:
    """
            messages = [
                ("system", system_query),
                ("user", user_query)
            ]

            class Representation_resolution(BaseModel):
                """Resolution of the written representation study, either proposing a replacement for the representation or marking it as irrelevant."""
                id: int = Field(description="Integer ID for the representation being resolved (as defined in the prompt).")
                appears_literally_in_text: bool = Field('Whether the written representation appears literally in the paragraphs (with corrections)')
                corrected_written_representation: Written_representation = Field("Correction for the originally proposed one.")

            class Representation_resolutions_list(BaseModel):
                """List of resolutions of the written representations study, either proposing replacement for the representations or marking them as irrelevant."""
                representation_resolutions_list: list[Representation_resolution] = Field(description="List of resolutions of the written representations study, either proposing replacement for the representations or marking them as irrelevant.")

            response = llm_api.invoke_client("non_thinking", messages, response_format=Representation_resolutions_list)

            for repr_resolution in response.representation_resolutions_list:
                orig_repr_uri = unfound_repr_uris_for_entity_list[repr_resolution.id]
                if repr_resolution.appears_literally_in_text:
                    # If LLM marks the representation as appearing, add the corrected representation only if it is different from the original.
                    orig_repr_str = kb_api.get_data_property_of_object(kb, orig_repr_uri, "representation_str")[0]
                    orig_repr_type = kb_api.get_data_property_of_object(kb, orig_repr_uri, "representation_type")[0]
                    new_repr = repr_resolution.corrected_written_representation
                    if new_repr.representation_str != orig_repr_str or new_repr.representation_type != orig_repr_type:
                        kb_api.add_representation_of_mathematical_entity(kb, new_repr, entity_uri)
                kb_api.remove_object_from_kb(orig_repr_uri, kb)

    
    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    return state

def remove_entities_without_representation_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Remove any Mathematical_entity that is not related to a Written_representation via a written_as object property."""

    logger.info("ENTERED 'remove_entities_without_representation_node' node")

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])
    entities_uris_list = kb_api.get_objects_of_owl_class("Mathematical_entities", kb)
    for entity_uri in entities_uris_list:
        reprs_uris = [r for l in kb_api.get_representations_of_object(kb, entity_uri).values() for r in l]
        if not reprs_uris:
            kb_api.remove_object_from_kb(entity_uri, kb)
            logger.info(f"Removed entity {entity_uri} as it did not have written representation in the Extract.")
    return state
    

def search_written_representations_in_whole_article_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Seach literal occurrence of written representations in the whole article (display/inline maths & plain text)"""

    logger.info("ENTERED 'search_written_representations_in_whole_article_node' node")
    
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    if state["new_entities_uris"]:
        math_repr_uris = []
        text_repr_uris = []
        for entity_uri in state["new_entities_uris"]:
            repr_dict_for_entity = kb_api.get_representations_of_object(kb, entity_uri)
            math_repr_uris.extend(repr_dict_for_entity["Mathematical_representation"])
            text_repr_uris.extend(repr_dict_for_entity["Text_representation"])
    else:
        math_repr_uris = kb_api.get_objects_of_owl_class("Mathematical_representation", kb)
        text_repr_uris = kb_api.get_objects_of_owl_class("Text_representation", kb)

    for repr_uri in math_repr_uris:
        repr_slt = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")[0])
        for disp_math_id, disp_math_info in article_processor.display_math_dict.items():
            exact_matches = search_slt_in_doc_slt(repr_slt, disp_math_info["slt_str"], flexible_format=False)
            if exact_matches:
                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Display_math with index_id {disp_math_id}")         
        for inl_math_id, inl_math_info in article_processor.inline_math_dict.items():
            exact_matches = search_slt_in_doc_slt(repr_slt, inl_math_info["slt_str"], flexible_format=False)
            if exact_matches:
                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, inl_math_id, "Inline_math")
                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Inline_math with index_id {inl_math_id}")

    for repr_uri in text_repr_uris:
        repr_str = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0])
        for chunk_id in range(len(article_processor.chunks)):
            if article_processor.find_str_in_chunk(repr_str, chunk_id):
                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, chunk_id, "Chunk")
                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                logging.info(f"Added found_in property for Text_representation with string {repr_str} towards Chunk with index_id {chunk_id}")
                            
    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state




def get_informal_properties_from_whole_paper_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Go chunk by chunk and entity by entity obtaining new mathematical properties"""

    logger.info("ENTERED 'get_informal_properties_from_whole_paper_node' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    system_query=f"""
You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
You are given some paragraphs from a scientific paper, with some mathematical formulation.
You are also given information about a mathematical entity that appears in the full paper and may (or may not) appear within those paragraphs.
The information consists of notation for it (textual and or LaTeX) and properties that have been observed in other sections.
You have two specific tasks. First, specify any new notation for the same exact mathematical entity. Then, determine whether exisiting properties are explicitly confirmed or revoked within these paragraphs (or nothing if no info is given) and state any new property that has been introduced in these paragraphs.
"""

    for chunk_id, chunk_info in enumerate(article_processor.chunks):

        chunk_uri = kb_api.get_object_uri_by_index_id(kb, chunk_id, "Chunk")
        base_user_query=f"""
Paragraphs: {chunk_info["text"]}
"""

        found_entities_and_repr_dict = kb_api.get_found_entity_representations(kb, chunk_uri)

        # TODO Whenever a new representation is detected through the one of these evaluations, it is not searched through the whole paper. Therefore future chunks where only this new representation appears will not be studied. 

        if state["new_entities_uris"]:
            found_entities_and_repr_dict = {k: v for k, v in found_entities_and_repr_dict.items() if str(k) in state["new_entities_uris"]}

        for found_entity_uri in found_entities_and_repr_dict.keys():
            entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, found_entity_uri).values() for r in l]
            reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in entity_repr_list])
            properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, found_entity_uri)
            properties_uris = list(properties_and_prop_enunciates_dict.keys())
            properties_enunciates = properties_and_prop_enunciates_dict.values()
            properties_str = ""
            for i_e, enun in enumerate(properties_enunciates):
                properties_str += f"\n            + {i_e}. {enun}"
            user_query = base_user_query + f"""
Mathematical entity information:
- Representations: {reprs_str}
- Properties:{properties_str}
"""
            class EntityUpdateStudy(BaseModel):
                """Results of the analysis of the stated entity and its properties against the new passage"""
                confirmed_properties_ids: list[int] = Field(description="IDs of properties defined by the user that are confirmed again in the passage")
                revoked_properties_ids: list[int] = Field(description="IDs of properties defined by the user that are revoked in the passage")
                new_properties: list[Mathematical_property] = Field(description="List of specific mathematical properties or characteristics of the entity. They may be resolved or unresolved")
                new_representations_for_same_entity: list[Written_representation] = Field(description="List of newly found written representations that represent the exact same mathematical object")

            messages = [
                ("system", system_query),
                ("user", user_query)
            ]

            response = llm_api.invoke_client("non_thinking", messages, response_format=EntityUpdateStudy)

            print(user_query)
            print(response)

            for confirmed_prop_id in response.confirmed_properties_ids:
                prop_uri = properties_uris[confirmed_prop_id]
                kb_api.add_object_property_to_kb(prop_uri, "confirmed_in", chunk_uri, kb)
            for revoked_prop_id in response.revoked_properties_ids:
                prop_uri = properties_uris[revoked_prop_id]
                kb_api.add_object_property_to_kb(prop_uri, "revoked_in", chunk_uri, kb)
            for new_prop in response.new_properties:
                prop_uri = kb_api.add_new_pydantic_object_to_kb(new_prop, kb, ["property_enunciate"])
                kb_api.add_object_property_to_kb(found_entity_uri, "has_property", prop_uri, kb)
                kb_api.add_object_property_to_kb(prop_uri, "proposed_in", chunk_uri, kb)
                if new_prop.is_confirmed:
                    kb_api.add_object_property_to_kb(prop_uri, "confirmed_in", chunk_uri, kb)
            for new_repr in response.new_representations_for_same_entity:
                repr_uri = kb_api.get_representation_uri_from_pydantic_model(new_repr)
                if kb_api.is_object_in_kb(repr_uri, kb):
                    # Representation already within the knowledge base. If it does appear in this chunk, assign it to the proposed entity.
                    # Otherwise ignore it.
                    if repr_uri in [r for d in found_entities_and_repr_dict.values() for r in d.values()]:
                        kb_api.add_object_property_to_kb(found_entity_uri, "written_as", repr_uri, kb)
                        print(f"Repres. {new_repr} was already present in chunk. Added written_as property for this entity")
                    else:
                        print(f"Repres. {new_repr} already exists in KB but is not found in the chunk. Ignoring.")
                        continue
                else:
                    kb_api.add_representation_of_mathematical_entity(kb, new_repr, found_entity_uri)
                    repr_class = kb_api.get_owl_class_of_object(kb,repr_uri)
                    if repr_class == "Mathematical_representation":
                        repr_type = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0])
                        repr_str = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0])
                        if repr_type == "latex":
                            slt_str = get_slt_str_from_latex(repr_str)
                        elif repr_type == "mathml":
                            slt_str = get_slt_str_from_mathml_str(repr_str)
                        else:
                            logger.warning(f"Type unknown for representation {new_repr}. Could not create SLT")
                            continue
                        kb_api.add_data_property_to_kb(repr_uri, "representation_slt", slt_str, kb)
                        logger.info(f"Created SLT '{slt_str}' for representation '{repr_str}'")
                        repr_slt = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")[0])
                        kb_api.add_object_property_to_kb(found_entity_uri, "written_as", repr_uri, kb)
                        for disp_math_id in chunk_info["display_math_ids"]:
                            disp_math_info = article_processor.display_math_dict[disp_math_id]
                            exact_matches = search_slt_in_doc_slt(repr_slt, disp_math_info["slt_str"], flexible_format=False)
                            if exact_matches:
                                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
                                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Display_math with index_id {disp_math_id}")         
                        for inl_math_id in chunk_info["inline_math_ids"]:
                            inl_math_info = article_processor.inline_math_dict[inl_math_id]
                            exact_matches = search_slt_in_doc_slt(repr_slt, inl_math_info["slt_str"], flexible_format=False)
                            if exact_matches:
                                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, inl_math_id, "Inline_math")
                                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Inline_math with index_id {inl_math_id}")
                        
                    elif repr_class == "Text_representation":
                        repr_str = str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0])
                        if article_processor.find_str_in_chunk(repr_str, chunk_id):
                            kb_api.add_object_property_to_kb(repr_uri, "found_in", chunk_uri, kb)
                            logging.info(f"Added found_in property for Text_representation with string {repr_str} towards Chunk with index_id {chunk_id}")

                    else:
                        logging.warning(f"Invalid OWL class {repr_class} for representation {repr_uri}.")

                    # Check if it was found through any of the previous searches. Otherwise, remove the representation altogether.
                    found_in_list = kb_api.get_object_property_of_object(kb, repr_uri, "found_in")
                    if not found_in_list:
                        print(f"Repres. {new_repr} was just created but is not found in the chunk. Deleting it")
                        kb_api.remove_object_from_kb(repr_str, kb)
            
    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state

def find_overlaps_in_proposed_entities_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Find whether any proposed entity is actually an expression incorporating one or more other entities."""

    logger.info("ENTERED 'find_overlaps_in_proposed_entities_node' node")
    
    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    def _llm_call_to_solve_overlap(entity_uri_small, repr_uri_small, repr_dict_small, entity_uri_large, repr_uri_large, repr_dict_large) -> bool:
        system_query=f"""
        You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
        You are given some paragraphs from a scientific paper, with some mathematical formulation.
        You are also given information two mathematical entities that appear in the full paper and may (or may not) appear within those paragraphs.
        The information consists of notation for it (LaTeX and possibly textual) and properties that have been observed in other sections.
        One of the representations of the first entity is included within the notation of the second.
        These overlapping representations will be specified and your task is to confirm whether the second entity does contain the first entity in that specific notation, or it they just share some symbols but are independent entities.
        """
        
        user_query=f"""
        Paragraphs: {article_processor.eoi["text"]}
        """

        for i, (entity_uri, repr_dict) in enumerate(((entity_uri_small, repr_dict_small), (entity_uri_large, repr_dict_large))):
            reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_dict_val in repr_dict.values() for repr_uri in repr_dict_val])
            properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, entity_uri)
            properties_enunciates = properties_and_prop_enunciates_dict.values()
            properties_str = ""
            for enun in properties_enunciates:
                properties_str += f"\n            + {enun}"

            user_query += f"""
        Mathematical entity {i}:
        - Representations: {reprs_str}
        - Properties:{properties_str}
        
        """

        latex_small = str(kb_api.get_data_property_of_object(kb, repr_uri_small, "representation_str")[0])
        latex_large = str(kb_api.get_data_property_of_object(kb, repr_uri_large, "representation_str")[0])
        user_query += f"""
        Is entity 0 ({latex_small}) part of entity 1 ({latex_large})?
        """

        messages = [
            ("system", system_query),
            ("user", user_query)
        ]

        class EntitiesOverlapResolution(BaseModel):
            """Resolution for the study of whether entity 0 is conatined within entity 1"""
            entity_1_contains_entity_0: bool = Field(description="Whether entity 1 contains entity 0 (True) or they are independent entities (False).")

        response = llm_api.invoke_client("non_thinking", messages, response_format=EntitiesOverlapResolution)

        return response.entity_1_contains_entity_0
        
    
    entities_uris_list = kb_api.get_objects_of_owl_class("Mathematical_entity", kb)
    for (entity_0_uri, entity_1_uri) in combinations(entities_uris_list, 2):
        entity_0_repr_dict = kb_api.get_representations_of_object(kb, entity_0_uri)
        entity_1_repr_dict = kb_api.get_representations_of_object(kb, entity_1_uri)
        entity_0_math_repr_list = entity_0_repr_dict["Mathematical_representation"]
        entity_1_math_repr_list = entity_1_repr_dict["Mathematical_representation"]
        for (repr_uri_0, repr_uri_1) in product(entity_0_math_repr_list, entity_1_math_repr_list):
            slt_0 = str(kb_api.get_data_property_of_object(kb, repr_uri_0, "representation_slt")[0])
            slt_1 = str(kb_api.get_data_property_of_object(kb, repr_uri_1, "representation_slt")[0])
            if len(slt_0) < len(slt_1) and set(slt_0) <= set(slt_1):
                exact_matches = search_slt_in_doc_slt(slt_0, slt_1)
                if exact_matches and _llm_call_to_solve_overlap(entity_0_uri, repr_uri_0, entity_0_repr_dict, entity_1_uri, repr_uri_1, entity_1_repr_dict):
                    kb_api.add_object_property_to_kb(entity_1_uri, "contains_entity", entity_0_uri, kb)
                    kb_api.add_object_property_to_kb(repr_uri_1, "contains_representation", repr_uri_0, kb)
                    logger.info(f"Added to knowledge base the fact that entity {entity_1_uri} as {slt_1}, contains entity {entity_0_uri} as {slt_0}")

            elif len(slt_1) < len(slt_0) and set(slt_1) <= set(slt_0):
                exact_matches = search_slt_in_doc_slt(slt_1, slt_0)
                if exact_matches and _llm_call_to_solve_overlap(entity_1_uri, repr_uri_1, entity_1_repr_dict, entity_0_uri, repr_uri_0, entity_0_repr_dict):
                    kb_api.add_object_property_to_kb(entity_0_uri, "contains_entity", entity_1_uri, kb)
                    kb_api.add_object_property_to_kb(repr_uri_0, "contains_representation", repr_uri_1, kb)
                    logger.info(f"Added to knowledge base the fact that entity {entity_0_uri} as {slt_0}, contains entity {entity_1_uri} as {slt_1}")
                    
            elif slt_0 == slt_1:


                system_query=f"""
        You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
        You are given some paragraphs from a scientific paper, with some mathematical formulation.
        You are also given information two mathematical entities that appear in the full paper and may (or may not) appear within those paragraphs.
        The information consists of notation for it (LaTeX and possibly textual) and properties that have been observed in other sections.
        One of the representations of the first entity is equal to one of the representations of the second entity.
        Your task is to solve this conflict by either removing one of the entities if it is redundant or erroneous, or keeping them both if it is essential. 
        Your output should be:
            0 - Do not remove any entity
            1 - Remove entity 1
            2 - Remove entity 2
        """
                
                user_query=f"""
        Paragraphs: {article_processor.eoi["text"]}
        """

                for i_e, e_uri in enumerate((entity_0_uri, entity_1_uri)):
                    entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, e_uri).values() for r in l]
                    reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in entity_repr_list])
                    properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, e_uri)
                    properties_enunciates = properties_and_prop_enunciates_dict.values()
                    properties_str = ""
                    for enun in properties_enunciates:
                        properties_str += f"\n            + {enun}"
        
                    user_query += f"""
                    Mathematical entity {i_e+1}:
                    - Representations: {reprs_str}
                    - Properties:{properties_str}
                    """  
                            
                messages = [
                            ("system", system_query),
                            ("user", user_query)
                        ]

                class EqualReprEntitiesResolution(BaseModel):
                    """Resolution for the study of whether entity 0 and entity 1 are independent and relevant"""
                    entity_to_remove: int = Field(description="Int identifier of the ntitiy to remove (or 0 to keep both).")
                
                # response = llm_api.invoke_client("non_thinking", messages, response_format=EqualReprEntitiesResolution)
                response = llm_api.invoke_client("thinking", messages, response_format=EqualReprEntitiesResolution)
                print(user_query)
                print(response)

                uri_to_remove = None
                if response.entity_to_remove == 0:
                    logger.info(f"LLM chose to keep both entities sharing SLT: {slt_0}")
                elif response.entity_to_remove == 1:
                    uri_to_remove = entity_0_uri
                elif response.entity_to_remove == 2:
                    uri_to_remove = entity_1_uri
                else:
                    logger.error(f"Invalid entity to remove ({response.entity_to_remove}) selected at conflict for SLT {slt_0}")

                if uri_to_remove is not None:
                    kb_api.remove_object_from_kb(uri_to_remove, kb)
                    kb_api.remove_orphan_representations_and_properties(kb)
                

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state



def segment_eoi_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Segment the equations in the extract of interest according to the mathematical entities within our knowledge base"""

    # TODO: Consider cases where multiple entities share the same representation.

    logger.info("ENTERED 'segment_eoi_node' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    unassigned_symbols_set = set()

    # TODO remove the next two lines
    if "segment_eoi_node_calls" not in state:
        state["segment_eoi_node_calls"] = 0

    # Assign a code variable name to each entity. It should remain the same between this node and the mioffan_segmentation_review_node
    all_mathematical_entities_uris = kb_api.get_objects_of_owl_class("Mathematical_entity", kb)
    for i, entity_uri in enumerate(all_mathematical_entities_uris):
        kb_api.add_data_property_to_kb(entity_uri, "code_variable_name", "placeholder_var_auto_"+str(i), kb)

    for disp_math_id in article_processor.eoi["display_math_ids"]:
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        # formula_slt= article_processor.display_math_dict[disp_math_id]["slt_str"]
        # formula_mathml_str = article_processor.display_math_dict[disp_math_id]["mathml_str"]
        found_entities_and_repr_dict = kb_api.get_found_entity_representations(kb, doc_part_uri)
        # matches_to_entity_dict = {}
        ordered_repr_and_entity_uris_list = []
        ordered_repr_slts_list = []
        for entity_uri, repr_dict in found_entities_and_repr_dict.items():
            # print("Next entity")
            for repr_uri in repr_dict["Mathematical_representation"]:
                ordered_repr_and_entity_uris_list.append({'entity_uri': entity_uri, 'repr_uri': repr_uri})
                ordered_repr_slts_list.append(str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")[0]))

        doc_mathml_str = article_processor.display_math_dict[disp_math_id]["mathml_str"]
        doc_slt = get_slt_from_mathml_str(doc_mathml_str)
        segment_doc_slt(ordered_repr_slts_list, doc_slt)
        segmented_doc_slt_str = doc_slt.tostring(include_equivalence_ids_list=True)
        # segmented_doc_slt_str = "[S!(¡::10.0.0::[S!σ¡::10.0.1:6.0.0::[S!u¡b::10.0.2:1.0.0::[S!&comma;¡::10.0.3::[S!v¡b::10.0.4:15.0.0:10.1.0:10.2.6::[S!)¡::10.0.5::[S!+¡::::[S!(¡::::[S!ν¡::0.0.0::[S!∇¡::::[S!u¡b::1.1.0::[S!&comma;¡::::[S!∇¡::::[S!v¡b::15.1.0::[S!)¡::::[S!−¡::::[S!(¡::::[S!∇¡::12.0.0::[S!u¡b::1.2.0::[S!∇¡::2.0.0::[S!ν¡::2.0.1:0.1.0::[S!&comma;¡::::[S!v¡b::15.2.0::[S!)¡::::[S!−¡::::[S!(¡::::[S!p¡::5.0.0::[S!&comma;¡::::[S!∇¡::11.0.0::[S!⋅¡::11.0.1::[S!v¡b::15.3.0::[S!)¡::::[S!=¡::::[S!(¡::::[S!f¡b::3.0.0::[S!&comma;¡::::[S!v¡b::15.4.0::[S!)¡::::[S!&comma;¡::::[S!(¡::::[S!q¡::9.0.0::[S!&comma;¡::::[S!∇¡::11.1.0::[S!⋅¡::11.1.1::[S!u¡b::1.3.0::[S!)¡::::[S!+¡::::[S!δ¡::13.0.0::[S!&lsqb;¡::::[S!(¡::::[S!∇¡::::[S!q¡::9.1.0::[S!&comma;¡::::[S!∇¡::::[S!p¡::5.1.0::[S!+¡::::[S!σ¡::6.1.0::[S!u¡b::1.4.0::[S!−¡::::[S!2¡::::[S!∇¡::12.1.0::[S!u¡b::1.5.0::[S!∇¡::2.1.0::[S!ν¡::2.1.1:0.2.0::[S!)¡::::[S!+¡::::[M!1x1::::[S!&rsqb;¡::::[S!=¡::::[S!δ¡::13.1.0::[S!(¡::::[S!f¡b::3.1.0::[S!&comma;¡::::[S!∇¡::::[S!q¡::9.2.0::[S!)¡::::],b[S!h¡::9.2.1::]]]]]]]]],b[S!Γ¡::7.0.0::],w[S!(¡::::[S!∇¡::::[S!q¡::9.3.0::[S!×¡::14.0.0::[S!n¡b::4.0.0::[S!&comma;¡::::[S!ν¡::0.3.0::[S!∇¡::8.0.0::[S!×¡::8.0.1:14.1.0::[S!u¡b::1.6.0::[S!)¡::::],b[S!h¡::1.6.1::]]]]]]]],b[S!h¡::9.3.1::]]]]]]]]],b[S!h¡::1.5.1::]],a[S!⊤¡::12.1.1::]]]],b[S!h¡::1.4.1::]]]],b[S!h¡::5.1.1::]]]],b[S!h¡::9.1.1::]]]]]]]],b[S!h¡::1.3.1::]]]]],b[S!h¡::9.0.1::]]]]],b[S!h¡::15.4.1::]]]]]]],b[S!h¡::15.3.1::]]]]],b[S!h¡::5.0.1::]]]]],b[S!h¡::15.2.1::]]]]],b[S!h¡::1.2.1::]],a[S!⊤¡::12.0.1::]]]]],b[S!h¡::15.1.1::]]]],b[S!h¡::1.1.1::]]]]]]],b[S!h¡::10.0.6:15.0.1::]]],b[S!h¡::10.0.7:1.0.1::]]]]"
        print(segmented_doc_slt_str)
        overlaps = find_segmentation_overlaps_with_same_query_slt(segmented_doc_slt_str)
        if overlaps:
            logger.error("Handling of segmentation overlap with the same query SLT is not implemented yet.")
        overlaps = find_segmentation_overlaps_with_different_query_slts(segmented_doc_slt_str)
        for i, repr in enumerate(ordered_repr_slts_list):
            print(f"{i}. {repr}")

        ignore_in_main_expression = []
        extra_expressions = []

        print(overlaps)
        for overlap in overlaps:
            index_0 = int(overlap[0].split('.')[0])
            index_1 = int(overlap[1].split('.')[0])
            slt_0 = ordered_repr_slts_list[index_0]
            slt_1 = ordered_repr_slts_list[index_1]
            if len(slt_0) < len(slt_1):
                segmentation_index_small = overlap[0]
                segmentation_index_large = overlap[1]
                repr_and_entity_uris_small = ordered_repr_and_entity_uris_list[index_0]
                repr_and_entity_uris_large = ordered_repr_and_entity_uris_list[index_1]
            else:
                segmentation_index_small = overlap[1]
                segmentation_index_large = overlap[0]
                repr_and_entity_uris_small = ordered_repr_and_entity_uris_list[index_1]
                repr_and_entity_uris_large = ordered_repr_and_entity_uris_list[index_0]

            entity_uri_small = repr_and_entity_uris_small["entity_uri"]
            entity_uri_large = repr_and_entity_uris_large["entity_uri"]
            repr_uri_small = repr_and_entity_uris_small["repr_uri"]
            repr_uri_large = repr_and_entity_uris_large["repr_uri"]

            contains_entity = entity_uri_small in kb_api.get_object_property_of_object(kb, entity_uri_large, "contains_entity")
            contains_representation = repr_uri_small in kb_api.get_object_property_of_object(kb, repr_uri_large, "contains_representation")

            if contains_entity and contains_representation:
                ignore_in_main_expression.append(segmentation_index_small)
                extra_expressions.append((segmentation_index_large, segmentation_index_small))
            else:
                # In case of overlap where the smaller entity is not contained within the larger, get only the larger one.
                # In this case we do not need to add a supplementary expression to break the larger expression down.
                ignore_in_main_expression.append(segmentation_index_small)

        macro_regex_pattern = re.compile(r"S!([^,\[\]]*)::::")
        matches = macro_regex_pattern.findall(segmented_doc_slt_str)

        for match in set(matches):
            symbol, style = match.split('¡')
            if symbol not in ["−", ")", "=", "+", "(", "&comma;", "&lsqb;", "&rsqb;"] and not symbol.isnumeric():
                unassigned_symbols_set.add((symbol,*[article_processor.mathvariant_flags_dict[c] for c in style]))

        mathml_with_macros = apply_all_macros_in_mathml_str(doc_slt, doc_mathml_str, macros_to_ignore = ignore_in_main_expression)
        print(mathml_with_macros)

        # Delete all previous Mathml_element objects for this Display_math.

        previous_mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem in previous_mathml_elements_and_groups:
            kb_api.remove_object_from_kb(mathml_elem, kb)

        # Set the newly obtained ones
        macro_ids_to_mathml_ids_dict = get_macro_ids_to_mathml_ids_from_segmented_mathml(mathml_with_macros)
        macro_ids_to_mathml_elements_or_groups_dict = dict()
        for macro_id, mathml_ids in macro_ids_to_mathml_ids_dict.items():
            repr_and_entity_uris_dict = ordered_repr_and_entity_uris_list[int(macro_id.split('.')[0])]
            mathml_elem_or_group_uri = kb_api.add_mathml_element_to_kb(kb, mathml_ids, doc_part_uri)
            kb_api.add_object_property_to_kb(repr_and_entity_uris_dict["entity_uri"], "is_meaning_of_mathml", mathml_elem_or_group_uri, kb)
            kb_api.add_object_property_to_kb(repr_and_entity_uris_dict["repr_uri"], "represents_mathml", mathml_elem_or_group_uri, kb)
            macro_ids_to_mathml_elements_or_groups_dict[macro_id] = mathml_elem_or_group_uri

        while extra_expressions:
            idxs_to_remove = []
            for i, (outer_macro_id, inner_macro_id) in enumerate(extra_expressions):
                if outer_macro_id in macro_ids_to_mathml_elements_or_groups_dict:
                    mathml_with_individual_macro = apply_single_macro_in_mathml_str(inner_macro_id, doc_slt, doc_mathml_str)
                    macro_ids_to_mathml_ids_dict = get_macro_ids_to_mathml_ids_from_segmented_mathml(mathml_with_individual_macro)
                    if len(macro_ids_to_mathml_ids_dict) > 1:
                        logger.error(f"Obtained multiple macro_id to mathml_id entries during examination of a single macro ({inner_macro_id})")
                    mathml_ids = macro_ids_to_mathml_ids_dict[inner_macro_id] 
                    repr_and_entity_uris_dict = ordered_repr_and_entity_uris_list[int(inner_macro_id.split('.')[0])]
                    mathml_elem_or_group_uri = kb_api.add_mathml_element_to_kb(kb, mathml_ids, doc_part_uri)
                    kb_api.add_object_property_to_kb(repr_and_entity_uris_dict["entity_uri"], "is_meaning_of_mathml", mathml_elem_or_group_uri, kb)
                    kb_api.add_object_property_to_kb(repr_and_entity_uris_dict["repr_uri"], "represents_mathml", mathml_elem_or_group_uri, kb)
                    macro_ids_to_mathml_elements_or_groups_dict[inner_macro_id] = mathml_elem_or_group_uri
                    outer_mathml_elem_or_group_uri = macro_ids_to_mathml_elements_or_groups_dict[outer_macro_id]
                    kb_api.add_object_property_to_kb(mathml_elem_or_group_uri, "sub_document_part_of", outer_mathml_elem_or_group_uri, kb)

                    idxs_to_remove.append(i)

            for i in sorted(idxs_to_remove, reverse=True):
                del(extra_expressions[i])

    if unassigned_symbols_set and state["segment_eoi_node_calls"] < 1:

        unassigned_symbols_str = ""
        for symbol_tuple in unassigned_symbols_set:
            full_style_str = " & ".join(symbol_tuple[1:])
            unassigned_symbols_str += f"{symbol_tuple[0]} ({full_style_str})\n" if full_style_str!="" else f"{symbol_tuple[0]}\n"

        
        system_query=f"""
        You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
        You are given some paragraphs from a scientific paper, with some mathematical formulation.
        You are also given information of mathematical entities that appear in the full paper and may (or may not) appear within those paragraphs.
        The information consists of notation for it (LaTeX and possibly textual) and properties that have been observed in other sections.
        These entities do not cover all of the symbols that appear within the mathematical expressions in the paragraph (or all of their instances).
        You will be proposed some symbols and you may propose new entities that use these (not necessarily alone) if appropriate.
        """

        user_query=f"""
        Paragraphs: {article_processor.eoi["text"]}
        """

        for i, entity_and_repr_uris_dict in enumerate(ordered_repr_and_entity_uris_list):
            entity_uri = entity_and_repr_uris_dict["entity_uri"]
            entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, entity_uri).values() for r in l]
            reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in entity_repr_list])
            properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, entity_uri)
            properties_enunciates = properties_and_prop_enunciates_dict.values()
            properties_str = ""
            for enun in properties_enunciates:
                properties_str += f"\n            + {enun}"

            user_query += f"""
        Mathematical entity {i}:
        - Representations: {reprs_str}
        - Properties:{properties_str}
        """
            
        user_query += f"""
        Unassigned symbols: 
        {unassigned_symbols_str}
        """
            
        messages = [
                    ("system", system_query),
                    ("user", user_query)
                ]
        
        response = llm_api.invoke_client("non_thinking", messages, response_format=Mathematical_entites_list)

        extract_id = article_processor.get_extract_id()
        extract_uri = kb_api.get_object_uri_by_index_id(kb, extract_id, "Extract")
    
        new_entities_uris = kb_api.add_entities_from_mathematical_entities_list(kb, response.mathematical_entities_list, extract_uri)

        state["new_entities_uris"] = new_entities_uris
        state["last_node_status"] = {
            "last_node": "segment_eoi_node",
            "should_rerun": True
        }

    else:
        
        state["last_node_status"] = {
            "last_node": "segment_eoi_node",
            "should_rerun": False
        }

    state["segment_eoi_node_calls"] += 1

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    return state

def wait_for_human_modification_of_segmentation_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """This node just sends the knowledge base to MioFFAn, waits for the user to modify the segmentation and retrieves the modified knowledge base"""

    logger.info("ENTERED 'wait_for_human_modification_of_segmentation_node' node")
    
    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])
    
    # Output knowledge base to MioFFAN
    # Retrieve modified knowledge base from MioFFAn

    # ========================================================
    # We will temporarily make modifications to the knowledge base manually here, to simulate the MioFFAN interaction
    
    # REMOVE LATER
    
    disp_math_id = article_processor.eoi["display_math_ids"][0]
    disp_math_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")

    def _add_new_entity_with_code_var_name(code_var_name):
        new_entity_info = Mathematical_entites_list(
            mathematical_entities_list = [{
            "representations_list": [],
            "properties_list": [],
            "is_standard_operator": False
        }])
        entities_uri = kb_api.add_entities_from_mathematical_entities_list(kb, new_entity_info.mathematical_entities_list, "")
        kb_api.add_data_property_to_kb(entities_uri[0], "code_variable_name", code_var_name, kb)
        return entities_uri[0]

    entity_1_uri = _add_new_entity_with_code_var_name("placeholder_manual_1")
    mathml_elem_or_group_uri = kb_api.add_mathml_element_to_kb(kb, "mi_534-mi_536", disp_math_uri)
    kb_api.add_object_property_to_kb(entity_1_uri, "is_meaning_of_mathml", mathml_elem_or_group_uri, kb)

    # ========================================================


    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb

    return state


def mioffan_segmentation_review_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Send segmentation info to MioFFAn and process the corrected ground truth retrieved back"""

    """
    The ouptut from MioFFAn's segmentation is presented in terms of:
        - Mathml_element objects comprising mathml ids of elements within the EoI's display maths.
        - Mathematical_entity objects linked to those Mathml elements and groups via the is_meaning_of_mathml object property.
    Within the rdflib knowledge base.
    Some of these Mathml_element and Mathematical_entity objects might have been created by this LLM-powered processor
    beforehand. In that case, they already have an appropriate Mathematical_representation associated to them.
    If a mathml element/group was added or the entity associated to an already-existing one was modifie, however, there will be no
    Mathematical_representation associated.

    As an example, the human reviewer might have added a group with mathml_id "mi_482-msub_90", which would correspond to:
    <mi mathvariant="normal" id="mi_482">∇</mi>
    <msub id="msub_90">
        <mrow>
        <mi mathvariant="bold-italic" id="mi_483">u</mi>
        </mrow>
        <mrow>
        <mi id="mi_484">h</mi>
        </mrow>
    </msub>
    
    In this case, we should get the SLT for this MathML snippet and check if there is any already-existing Mathematical_representation with the same one.
    If so, just link that one to the Mathml_group through represents_mathml and to the corresponding Mathematical_entity through written_as

    Note that, for the new entities written by the user, we do not take any information within the description or formal properties fields.
    That infromation will be discarded to get it automatically from the paper. Corrections by the human reviewer in that sense will come later on.
    """

    logger.info("ENTERED 'mioffan_segmentation_review_node' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])


    for disp_math_id in article_processor.eoi["display_math_ids"]:

        # Check representations for the mathml_element objects in the Display_math object.
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")

        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)

        for mathml_elem_uri in mathml_elements_and_groups:
            mathml_ids = str(kb_api.get_data_property_of_object(kb, mathml_elem_uri, "index_id")[0])
            linked_repr_uris_list = kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "represents_mathml")
            linked_entity_uri = kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "is_meaning_of_mathml")[0]
            if len(linked_repr_uris_list) >= 1:
                # Representation already exists and is linked to the Mathml_element, but might not be linked to the corresponding Mathematical_entity
                linked_repr_uri = linked_repr_uris_list[0]
                repr_list_of_linked_entity = kb_api.get_representations_of_object(kb, linked_entity_uri)
                if linked_repr_uri not in repr_list_of_linked_entity:
                    kb_api.add_object_property_to_kb(linked_entity_uri, "written_as", linked_repr_uri, kb)
                if len(linked_repr_uris_list) > 1:
                    logger.error(f"Multiple objects are linked to Mathml_element {mathml_ids} through the represents_mathml property. Taking only the first one.")
            else:
                # Representation is not linked to the Mathml_element, and may or may not exist.
                mathml_fragment = get_fragment_of_mathml_based_on_mathml_ids(mathml_ids.split('-'), article_processor.display_math_dict[disp_math_id]["mathml_str"])
                if mathml_fragment is None:
                    logger.error(f"Could not get a MathML fragment with mathml ids {mathml_ids.split('-')} from Display_math {disp_math_id}")
                    continue
                else:
                    mathml_fragment_slt = get_slt_str_from_mathml_str(mathml_fragment)
                    equivalent_representations_list = kb_api.get_mathematical_representations_by_slt(kb, mathml_fragment_slt)
    
                    if equivalent_representations_list:
                        equivalent_repr_uri = equivalent_representations_list[0]
                        kb_api.add_object_property_to_kb(linked_entity_uri, "written_as", equivalent_repr_uri, kb)
                        kb_api.add_object_property_to_kb(equivalent_repr_uri, "represents_mathml", mathml_elem_uri, kb)
                        logger.info(f"MathML fragment with mathml_ids {mathml_ids} corresponds to already-existing Mathematical_representation.")
                    else:
                        logger.info(f"Adding new Mathematical_representation for MathML fragment with mathml_ids {mathml_ids}.")
                        latex_fragment = mathml_to_latex(mathml_fragment)
                        # Check that SLT from latex is still the same (it should be)
                        if mathml_fragment_slt == get_slt_str_from_latex(latex_fragment):
                            new_representation = Written_representation(
                                representation_str = latex_fragment,
                                representation_type = "latex"
                            )
                        else:
                            logger.error(f"Original MathML and derived latex fragment ({latex_fragment}) are not equal. Continuing by using MathML only.")
                            new_representation = Written_representation(
                                representation_str = mathml_fragment,
                                representation_type = "mathml"
                            )
                        repr_uri = kb_api.add_representation_of_mathematical_entity(kb, new_representation, linked_entity_uri)
                        kb_api.add_data_property_to_kb(repr_uri, "representation_slt", mathml_fragment_slt, kb)
                        kb_api.add_object_property_to_kb(linked_entity_uri, "written_as", repr_uri, kb)
                        kb_api.add_object_property_to_kb(repr_uri, "represents_mathml", mathml_elem_uri, kb)
        
                            
    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state