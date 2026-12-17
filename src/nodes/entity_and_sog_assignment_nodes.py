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
    Written_representation,
    Mathematical_property,
    Written_representation,
    Source_of_grounding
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

def search_eoi_math_representations_within_article_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Seach literal occurrence of mathematical representations in the whole article (display/inline maths & plain text) this time only for those representations associated to Mathml_element objects within the EoI"""

    logger.info("ENTERED 'search_eoi_math_representations_within_article_node' node")
    
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    repr_to_search_set = set()

    for disp_math_id in article_processor.eoi["display_math_ids"]:
    
        # Check representations for the mathml_element objects in the Display_math object.
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem_uri in mathml_elements_and_groups:
            repr_to_search_set.add(kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "represents_mathml")[0])

    for repr_uri in repr_to_search_set:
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

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state

def get_informal_properties_for_new_entities_at_eoi_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Go chunk by chunk and entity by entity obtaining new mathematical properties. This, only for the new entities associated to the EoI"""

    logger.info("ENTERED 'get_informal_properties_for_new_entities_at_eoi' node")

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

    entities_to_study_set = set()
    
    for disp_math_id in article_processor.eoi["display_math_ids"]:
    
        # Check representations for the mathml_element objects in the Display_math object.
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem_uri in mathml_elements_and_groups:
            candidate_entity_uri = kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "is_meaning_of_mathml")[0]
            properties_list = kb_api.get_properties_of_object(kb, candidate_entity_uri)
            if not properties_list:
                entities_to_study_set.add(candidate_entity_uri)


    for chunk_id, chunk_info in enumerate(article_processor.chunks):

        chunk_uri = kb_api.get_object_uri_by_index_id(kb, chunk_id, "Chunk")
        base_user_query=f"""
Paragraphs: {chunk_info["text"]}
"""
        
        found_entities_and_repr_dict = kb_api.get_found_entity_representations(kb, chunk_uri)
        # TODO Whenever a new representation is detected through the one of these evaluations, it is not searched through the whole paper. Therefore future chunks where only this new representation appears will not be studied. 
        
   
        for query_entity_uri in entities_to_study_set:
            entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, query_entity_uri).values() for r in l]
            reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in entity_repr_list])
                        
            if query_entity_uri not in found_entities_and_repr_dict.keys():
                logger.info(f"Entity with representations {reprs_str} not found in chunk {chunk_id}. Skipping informal properties collection for it.")
                continue

            properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, query_entity_uri)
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
                kb_api.add_object_property_to_kb(query_entity_uri, "has_property", prop_uri, kb)
                kb_api.add_object_property_to_kb(prop_uri, "proposed_in", chunk_uri, kb)
                if new_prop.is_confirmed:
                    kb_api.add_object_property_to_kb(prop_uri, "confirmed_in", chunk_uri, kb)
            for new_repr in response.new_representations_for_same_entity:
                repr_uri = kb_api.get_representation_uri_from_pydantic_model(new_repr)
                if kb_api.is_object_in_kb(repr_uri, kb):
                    # Representation already within the knowledge base. If it does appear in this chunk, assign it to the proposed entity.
                    # Otherwise ignore it.
                    if repr_uri in [r for d in found_entities_and_repr_dict.values() for r in d.values()]:
                        kb_api.add_object_property_to_kb(query_entity_uri, "written_as", repr_uri, kb)
                        print(f"Repres. {new_repr} was already present in chunk. Added written_as property for this entity")
                    else:
                        print(f"Repres. {new_repr} already exists in KB but is not found in the chunk. Ignoring.")
                        continue
                else:
                    kb_api.add_representation_of_mathematical_entity(kb, new_repr, query_entity_uri)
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
                        kb_api.add_object_property_to_kb(query_entity_uri, "written_as", repr_uri, kb)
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


def unify_equivalent_entities_within_eoi_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """Compare the current entities that form part of the EoI and decide whether any groups of them are actually the same entity with different representations. Example (f vs f(x))"""

    logger.info("ENTERED 'unify_equivalent_entities_within_eoi_node' node")
    
    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    entities_to_study_set = set()
    
    for disp_math_id in article_processor.eoi["display_math_ids"]:
    
        # Check representations for the mathml_element objects in the Display_math object.
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem_uri in mathml_elements_and_groups:
            entities_to_study_set.add(kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "is_meaning_of_mathml")[0])

    system_query=f"""
You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
You are given some paragraphs from a scientific paper, with some mathematical formulation.
You are also given information about a series of mathematical entities that appear within those paragraphs.
The information consists of notation for it (textual and or LaTeX) and properties that have been observed in other sections.
Your task is to check wether any of these entities is just the same as any of the other ones, just with another written representation.
"""
    user_query=f"""
Paragraphs: {article_processor.eoi["text"]}
"""

    for i, entity_uri in enumerate(entities_to_study_set):
        entity_repr_dict = kb_api.get_representations_of_object(kb, entity_uri)
        reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_dict_val in entity_repr_dict.values() for repr_uri in repr_dict_val])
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

    messages = [
        ("system", system_query),
        ("user", user_query)
    ]

    class EquivalencyStudyResolution(BaseModel):
        """Results of the analysis of the stated entities against the new passage"""
        equivalent_entities_groups: list[list[int]] = Field(description="List of groups of entities that are actually the same entity with different representations. Each group is a list of indices of the entities that are equivalent")
    
    response = llm_api.invoke_client("non_thinking", messages, response_format=EquivalencyStudyResolution)

    if response.equivalent_entities_groups:
        for group in response.equivalent_entities_groups:
            if len(group) > 1:
                logger.warning(f"Entities {group} are marked as equivalent, but the merging process is not implemented yet.")
    else:
        logger.info("No equivalent entities found within the EoI.")

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state


def assign_sogs_to_informal_properties_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """For each chunk, check the Mathematical_property objects that have been either proposed or confirmed in it, and check for the specific HTML spans that state it"""

    logger.info("ENTERED 'assign_sogs_to_informal_properties_node' node")
    
    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    entities_to_study_and_repr_string_dict = {}
    for disp_math_id in article_processor.eoi["display_math_ids"]:
        # Check representations for the mathml_element objects in the Display_math object.
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem_uri in mathml_elements_and_groups:
            entity_uri = kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "is_meaning_of_mathml")[0]
            if entity_uri not in entities_to_study_and_repr_string_dict:
                entity_repr_dict = kb_api.get_representations_of_object(kb, entity_uri)
                repr_strs_list = [str(kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]) for repr_dict_val in entity_repr_dict.values() for repr_uri in repr_dict_val]
                entities_to_study_and_repr_string_dict[entity_uri] = ", ".join(repr_strs_list)

    first_entity_uri = list(entities_to_study_and_repr_string_dict.keys())[1]
    entities_to_study_and_repr_string_dict = {first_entity_uri: entities_to_study_and_repr_string_dict[first_entity_uri]} # For now, only the first entity is studied. The rest are ignored. This is because the current implementation of this node is not able to handle multiple entities at once.

    ordered_entity_and_sog_id_list = []
    ordered_pairs_to_rerank = []
    property_and_chunk_group_indexes = []
    for chunk_id, chunk_info in enumerate(article_processor.chunks):

        chunk_uri = kb_api.get_object_uri_by_index_id(kb, str(chunk_id), "Chunk")
        chunk_windows = article_processor.get_chunk_text_latex_and_html_ids_by_sentence(chunk_id)

        properties_to_study = set() 
        properties_to_study.update(kb_api.get_subject_of_object_property(kb, chunk_uri, "proposed_in"))
        properties_to_study.update(kb_api.get_subject_of_object_property(kb, chunk_uri, "confirmed_in"))

        for property_uri in properties_to_study:
            property_enunciate = str(kb_api.get_data_property_of_object(kb, property_uri, "property_enunciate")[0])
            entity_uri = kb_api.get_subject_of_object_property(kb, property_uri, "has_property")[0]
            if entity_uri in entities_to_study_and_repr_string_dict.keys():
                repr_str = entities_to_study_and_repr_string_dict[entity_uri]
                hypothesis= '[' + repr_str + '] ' + property_enunciate
                property_and_chunk_group_indexes.append([])
                for window in chunk_windows:
                    ordered_pairs_to_rerank.append((window["text"], hypothesis))
                    ordered_entity_and_sog_id_list.append((entity_uri, window["html_ids"]))
                    property_and_chunk_group_indexes[-1].append(len(ordered_pairs_to_rerank) - 1)

            if len(ordered_pairs_to_rerank) >= 200:
                logger.info("Reranking set of {} hypothesis-premise pairs".format(len(ordered_pairs_to_rerank)))
                premise_scores = llm_api.invoke_rerank_client(ordered_pairs_to_rerank)
                for property_and_chunk_group_idxs in property_and_chunk_group_indexes:
                    group_scores = [premise_scores[idx] for idx in property_and_chunk_group_idxs]
                    best_score = max(group_scores)
                    if best_score >= 0.9:
                        best_premise_idx = property_and_chunk_group_idxs[group_scores.index(best_score)]
                        selected_entity_and_sog_id = ordered_entity_and_sog_id_list[best_premise_idx]
                        source_of_grounding = Source_of_grounding(index_id=selected_entity_and_sog_id[1])
                        sog_uri = kb_api.get_hash_uri_from_pydantic_model_property(source_of_grounding, "index_id")
                        if not kb_api.is_object_in_kb(sog_uri, kb):
                            kb_api.add_new_pydantic_object_to_kb(source_of_grounding,kb, data_properties = ["index_id"], object_uri=sog_uri)
                        kb_api.add_object_property_to_kb(selected_entity_and_sog_id[0], "grounded_via", sog_uri, kb)

                ordered_entity_and_sog_id_list = []
                ordered_pairs_to_rerank = []
                property_and_chunk_group_indexes = []

    serialized_kb = kb.serialize(format="ttl")
    state["knowledge_base"] = serialized_kb
    state["last_node_status"] = {}
    return state

def get_entity_descriptions_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    """For each entity, compare the properties against the SoGs. """
    
    logger.info("ENTERED 'get_entity_descriptions_node' node")
    
    llm_api = runtime.context["llm_api"]
    article_processor = runtime.context["article_processor"]

    kb = kb_api.parse_kb_from_string(state["knowledge_base"])

    system_query=f"""
    You are a research assistant providing assistance to understanding scientific papers. Specifically, understanding mathematical formulations within them.
    You are given some paragraphs from a scientific paper, with some mathematical formulation.
    You are also given about a mathematical entity that appears within those paragraphs.
    The information consists of notation for it (textual and or LaTeX) and some informal properties that have been collected from the article.
    Your task is to compare the informal properties against the explicit content within the article paragraphs and summarize the informal properties into a refined description.
    Take into account that the user will have access to both the article paragraphs content (highlighted on the whole article text) and the generated description, so avoid redundancies in the latter one.
    """

    entities_to_study = set()
    for disp_math_id in article_processor.eoi["display_math_ids"]:
        doc_part_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")
        mathml_elements_and_groups = kb_api.get_all_mathml_elements_in_subdocument_part(kb, doc_part_uri)
        for mathml_elem_uri in mathml_elements_and_groups:
            entity_uri = kb_api.get_subject_of_object_property(kb, mathml_elem_uri, "is_meaning_of_mathml")[0]
            entities_to_study.add(entity_uri)

    for entity_uri in entities_to_study:
        entity_repr_list = [r for l in kb_api.get_representations_of_object(kb, entity_uri).values() for r in l]
        reprs_str = ', '.join([kb_api.get_data_property_of_object(kb, repr_uri, "representation_str")[0]+' ('+kb_api.get_data_property_of_object(kb, repr_uri, "representation_type")[0]+')' for repr_uri in entity_repr_list])
        properties_and_prop_enunciates_dict = kb_api.get_properties_of_object(kb, entity_uri)
        properties_enunciates = properties_and_prop_enunciates_dict.values()
        properties_str = ""
        for enun in properties_enunciates:
            properties_str += f"\n            + {enun}"
        sog_html_indexes_list = [str(kb_api.get_data_property_of_object(kb, sog_uri, "index_id")[0]) for sog_uri in kb_api.get_object_property_of_object(kb, entity_uri, "grounded_via")]
        print(f"SoG indexes: {sog_html_indexes_list}")
        sog_contents_list = article_processor.get_text_in_html_indexes_batch(sog_html_indexes_list)
        sog_contents_str = ""
        for sog_content in sog_contents_list:
            sog_contents_str += f"\n            + {sog_content}"

        # if sog_contents_str:
        user_query = f"""
Article paragraphs:
    {sog_contents_str}

Mathematical entity information:
- Representations: {reprs_str}
- Informal properties:{properties_str}
"""
        messages = [
            ("system", system_query),
            ("user", user_query)
        ]

        class EntityDescription(BaseModel):
            """Single string describing the nature of a Mathematical entity."""
            entity_description_str: str = Field(description="Single string describing the nature of a Mathematical entity.")

        response = llm_api.invoke_client("non_thinking", messages, response_format = EntityDescription)

        print(user_query)
        print(response.entity_description_str)

        kb_api.add_data_property_to_kb(entity_uri, "entity_description_str", response.entity_description_str, kb)


def wait_for_human_modification_of_entities_sogs_and_descriptions_node(state: GraphState, runtime: Runtime[GraphContext]) -> GraphState:
    pass
    # """This node just sends the knowledge base to MioFFAn, waits for the user to modify the assigned entities and the SoGs and description for each, and retrieves the modified knowledge base"""

    # logger.info("ENTERED 'wait_for_human_modification_of_entities_sogs_and_descriptions_node' node")
    
    # llm_api = runtime.context["llm_api"]
    # article_processor = runtime.context["article_processor"]

    # kb = kb_api.parse_kb_from_string(state["knowledge_base"])
    
    # # Output knowledge base to MioFFAN
    # # Retrieve modified knowledge base from MioFFAn

    # # ========================================================
    # # We will temporarily make modifications to the knowledge base manually here, to simulate the MioFFAN interaction
    
    # # REMOVE LATER
    
    # disp_math_id = article_processor.eoi["display_math_ids"][0]
    # disp_math_uri = kb_api.get_object_uri_by_index_id(kb, disp_math_id, "Display_math")

    # def _add_new_entity_with_code_var_name(code_var_name):
    #     new_entity_info = Mathematical_entites_list(
    #         mathematical_entities_list = [{
    #         "representations_list": [],
    #         "properties_list": [],
    #         "is_standard_operator": False
    #     }])
    #     entities_uri = kb_api.add_entities_from_mathematical_entities_list(kb, new_entity_info.mathematical_entities_list, "")
    #     kb_api.add_data_property_to_kb(entities_uri[0], "code_variable_name", code_var_name, kb)
    #     return entities_uri[0]

    # entity_1_uri = _add_new_entity_with_code_var_name("placeholder_manual_1")
    # mathml_elem_or_group_uri = kb_api.add_mathml_element_to_kb(kb, "mi_534-mi_536", disp_math_uri)
    # kb_api.add_object_property_to_kb(entity_1_uri, "is_meaning_of_mathml", mathml_elem_or_group_uri, kb)

    # # ========================================================


    # serialized_kb = kb.serialize(format="ttl")
    # state["knowledge_base"] = serialized_kb

    # return state



