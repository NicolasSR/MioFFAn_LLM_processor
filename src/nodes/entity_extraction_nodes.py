import logging
import re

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
from src.lib.equation_utils import get_slt_str_from_latex, get_slt_str_from_mathml_str, search_slt_in_doc_slt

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
    

def disambiguate_entities_against_expressions_from_extract_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Determine whether representations containing other representations should represent expressions or entities, or the entity should be removed"""

    logger.info("ENTERED 'disambiguate_entities_against_expressions_from_extract_node' node")

    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    slts_dict = {}
    for math_repr_uri in kb_api.get_objects_of_owl_class("Mathematical_representation", kb):
        slt = kb_api.get_data_property_of_object(kb, math_repr_uri, "representation_slt")[0]
        slts_dict[slt] = math_repr_uri

    system_query=f"""
    You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
    You are given some paragraphs from a scientific paper, with some mathematical formulation.
    You are also given infromation about two mathematical concepts found within those paragraphs.
    Your task is to determine whether the second concept is a mathematical expression using the first concept among others, or whether it is a different named mathematical entity by itself.
    """
    base_user_query=f"""
    Paragraphs: {article_processor.get_extract_text()}
    """

    for slt_query, uri_query in slts_dict.items():
        for slt_doc, uri_doc in slts_dict.items():
            if uri_query==uri_doc:
                continue

            exact_matches = search_slt_in_doc_slt(slt_query,slt_doc)
            if not exact_matches:
                continue

            logger.info(f"Found {slt_query} within {slt_doc}")

            query_entity_uri = kb_api.get_objects_for_representation(uri_query, kb)[0]
            doc_entity_uri = kb_api.get_objects_for_representation(uri_doc, kb)[0]
            query_entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, query_entity_uri).values() for r in l]
            doc_entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, doc_entity_uri).values() for r in l]
            query_reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in query_entity_repr_list])
            doc_reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in doc_entity_repr_list])
            query_property_enunciates = kb_api.get_property_enunciates_of_math_entity(kb, query_entity_uri)
            query_properties_str = "\n            + ".join(query_property_enunciates)
            doc_property_enunciates = kb_api.get_property_enunciates_of_math_entity(kb, doc_entity_uri)
            doc_properties_str = "\n            + ".join(doc_property_enunciates)

            user_query = base_user_query + f"""
        Concept 1's information:
        - Representations: {query_reprs_str}
        - Properties:
            + {query_properties_str}

        Concept 2's information:
        - Representations: {doc_reprs_str}
        - Properties:
            + {doc_properties_str}

        Independence resolution:
        """

            messages = [
                ("system", system_query),
                ("user", user_query)
            ]

            class Expression_vs_entity_resolution(BaseModel):
                """Resolution for the study of whether the second concept is an expression or a named mathematical entity."""
                concept_2_is_expression: bool = Field(description="Whether Concept 2 is a mathematical expression that mentions Concept 1 (True) or a named mathematical entity by itself (False).")

            response = llm_api.invoke_client("non_thinking", messages, response_format=Expression_vs_entity_resolution)

            print(user_query)
            print(response)
        

    # search_slt_in_doc_slt

    state["last_node_status"] = {}

    return state


def search_written_representations_in_whole_article_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Seach literal occurrence of written representations in the whole article (display/inline maths & plain text)"""

    logger.info("ENTERED 'search_written_representations_in_whole_article_node' node")
    
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    math_repr_uris = kb_api.get_objects_of_owl_class("Mathematical_representation", kb)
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

    text_repr_uris = kb_api.get_objects_of_owl_class("Text_representation", kb)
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
                if kb_api.is_object_in_kb(repr_uri):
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
                        repr_type = kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")
                        repr_str = kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")
                        if repr_type == "latex":
                            slt_str = get_slt_str_from_latex(repr_str)
                        elif repr_type == "mathml":
                            slt_str = get_slt_str_from_mathml_str(repr_str)
                        else:
                            logger.warning(f"Type unknown for representation {new_repr}. Could not create SLT")
                            continue
                        kb_api.add_data_property_to_kb(repr_uri, "representation_slt", slt_str, kb)
                        logger.info(f"Created SLT '{slt_str}' for representation '{repr_str}'")
                        repr_slt = kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")
                        kb_api.add_object_property_to_kb(found_entity_uri, "written_as", repr_uri, kb)
                        for disp_math_id in chunk_info["display_math_ids"]:
                            disp_math_info = article_processor.display_math_dict[disp_math_id]
                            exact_matches = search_slt_in_doc_slt(repr_slt, disp_math_info["slt_str"], flexible_format=False)
                            if exact_matches:
                                doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
                                kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
                                logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Display_math with index_id {disp_math_id}")         
                        for inl_math_id in chunk_info["inline_math_ids"]:
                            inl_math_info = article_processor.display_math_dict[inl_math_id]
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
            
        # for entity_uri, repr_dict in found_entities_and_repr_dict.items():
        #     print(f"Entity {entity_uri}")
        #     repr_uris_list = [str(r) for l in repr_dict.values() for r in l]
        #     print([str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]) for repr_uri in repr_uris_list])
        
        # repr_uris_list = [r for l in found_entities_and_repr_dict.values() for r in l]
        # print([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str") for repr_uri in repr_uris_list])

        # print([str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]) for repr_uri in repr_uris_list])


        # for entity_uri in entities_uris:

        #     # Check whether any of the representations of the entity appears in the chunk
        #     entity_repr_dict = kb_api.get_representations_of_object(kb, entity_uri)

        #     # def get_unfound_entity_representations(kb, chunk_uri)
        #     for repr_uri in entity_repr_dict["Mathematical_representation"]:
        #         repr_slt = kb_api.get_data_property_of_object(kb, repr_uri, "representation_slt")
        #         exact_match_locations = article_processor.find_slt_in_chunk(repr_slt, chunk_id)
        #         for id in exact_match_locations["display_math"]:
        #             doc_part_uri = kb_api.get_object_uri_by_index_id(kb, id, "Display_math")
        #             kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
        #             logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Display_math with index_id {id}")
        #         for id in exact_match_locations["inline_math"]:
        #             doc_part_uri = kb_api.get_object_uri_by_index_id(kb, id, "Inline_math")
        #             kb_api.add_object_property_to_kb(repr_uri, "found_in", doc_part_uri, kb)
        #             logging.info(f"Added found_in property for Mathematical_representation with SLT {repr_slt} towards Inline_math with index_id {id}")

        #     for repr_uri in entity_repr_dict["Text_representation"]:
        #         repr_str = kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")

        #         if exact_match_locations:
        #             kb_api.add_object_property_to_kb(repr_uri, "found_in", extract_uri, kb)
        #             logging.info(f"Added found_in property for Text_representation with string {repr_str} towards Extract index_id {article_processor.get_extract_id()}")
                

    return state