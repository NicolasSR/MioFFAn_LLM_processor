from __future__ import annotations

import logging
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver

from src.graph_state import GraphState, GraphContext

from src.nodes.entity_extraction_nodes import (
    ner_on_extract_node,
    deduplicate_entities_from_extract_node,
    get_missing_slts_node,
    ensure_findable_representations_on_extract_node,
    remove_entities_without_representation_node,
    search_written_representations_in_whole_article_node,
    get_informal_properties_from_whole_paper_node,
    find_overlaps_in_proposed_entities_node,
    segment_eoi_node,
    wait_for_human_modification_of_segmentation_node,
    mioffan_segmentation_review_node
)
from src.nodes.entity_and_sog_assignment_nodes import (
    search_eoi_math_representations_within_article_node,
    get_informal_properties_for_new_entities_at_eoi_node,
    unify_equivalent_entities_within_eoi_node,
    assign_sogs_to_informal_properties_node,
    get_entity_descriptions_node
)
from src.nodes.conditional_edges import (
    should_rerun_deduplicate_entities_from_extract_node,
    should_rerun_ensure_findable_representations_on_extract_node,
    should_rerun_from_deduplicate_entities
)

logger = logging.getLogger(__name__)

def _build_graph() -> StateGraph:
    """Build the LangGraph workflow."""

    graph = StateGraph(GraphState, context_schema=GraphContext)

    graph.add_node("ner_on_extract_node", ner_on_extract_node)
    graph.add_node("deduplicate_entities_from_extract_node", deduplicate_entities_from_extract_node)
    graph.add_node("get_missing_slts_node", get_missing_slts_node)
    graph.add_node("ensure_findable_representations_on_extract_node", ensure_findable_representations_on_extract_node)
    graph.add_node("remove_entities_without_representation_node", remove_entities_without_representation_node)
    graph.add_node("search_written_representations_in_whole_article_node", search_written_representations_in_whole_article_node)
    graph.add_node("get_informal_properties_from_whole_paper_node", get_informal_properties_from_whole_paper_node)
    graph.add_node("find_overlaps_in_proposed_entities_node",find_overlaps_in_proposed_entities_node)
    graph.add_node("segment_eoi_node", segment_eoi_node)
    graph.add_node("wait_for_human_modification_of_segmentation_node", wait_for_human_modification_of_segmentation_node)
    graph.add_node("mioffan_segmentation_review_node", mioffan_segmentation_review_node)
    graph.add_node("search_eoi_math_representations_within_article_node", search_eoi_math_representations_within_article_node)
    graph.add_node("get_informal_properties_for_new_entities_at_eoi_node", get_informal_properties_for_new_entities_at_eoi_node)
    graph.add_node("unify_equivalent_entities_within_eoi_node", unify_equivalent_entities_within_eoi_node)
    graph.add_node("assign_sogs_to_informal_properties_node", assign_sogs_to_informal_properties_node)
    graph.add_node("get_entity_descriptions_node", get_entity_descriptions_node)
    
    graph.add_edge(START, "ner_on_extract_node")
    graph.add_edge("ner_on_extract_node", "deduplicate_entities_from_extract_node")
    graph.add_conditional_edges(
        "deduplicate_entities_from_extract_node",
        should_rerun_deduplicate_entities_from_extract_node,
        {
            "rerun": "deduplicate_entities_from_extract_node",
            "continue": "get_missing_slts_node"
        }
    )
    graph.add_edge("get_missing_slts_node", "ensure_findable_representations_on_extract_node")
    graph.add_conditional_edges(
            "ensure_findable_representations_on_extract_node",
            should_rerun_ensure_findable_representations_on_extract_node,
            {
                "rerun": "get_missing_slts_node",
                "continue": "remove_entities_without_representation_node"
            }
        )
    graph.add_edge("remove_entities_without_representation_node", "search_written_representations_in_whole_article_node")
    graph.add_edge("search_written_representations_in_whole_article_node", "get_informal_properties_from_whole_paper_node")
    graph.add_edge("get_informal_properties_from_whole_paper_node", "find_overlaps_in_proposed_entities_node")
    graph.add_edge("find_overlaps_in_proposed_entities_node", "segment_eoi_node")
    graph.add_conditional_edges(
        "segment_eoi_node",
        should_rerun_from_deduplicate_entities,
        {
            "rerun": "deduplicate_entities_from_extract_node",
            "continue": "wait_for_human_modification_of_segmentation_node"
        }
    )
    wait_for_human_modification_of_segmentation_node
    graph.add_edge("wait_for_human_modification_of_segmentation_node", "mioffan_segmentation_review_node")
    graph.add_edge("mioffan_segmentation_review_node", "search_eoi_math_representations_within_article_node")
    graph.add_edge("search_eoi_math_representations_within_article_node", "get_informal_properties_for_new_entities_at_eoi_node")
    graph.add_edge("get_informal_properties_for_new_entities_at_eoi_node", "unify_equivalent_entities_within_eoi_node")
    graph.add_edge("unify_equivalent_entities_within_eoi_node", "assign_sogs_to_informal_properties_node")
    graph.add_edge("assign_sogs_to_informal_properties_node", "get_entity_descriptions_node")
    graph.add_edge("get_entity_descriptions_node", END)

    return graph


def build_and_run_graph(initial_state, config, context, checkpoint_path, restart_from):
    graph = _build_graph()
    with SqliteSaver.from_conn_string(checkpoint_path) as memory:
        """Compile and return the runnable graph."""
        compiled_graph = graph.compile(checkpointer=memory)

        if restart_from is not None:
            checkpoints = list(compiled_graph.get_state_history(config))
            if restart_from == "print_results":
                last_checkpoint = checkpoints[0]
                return last_checkpoint.values
            restart_checkpoint_id = restart_from
            # matched_ids = [snapshot.config["configurable"]["checkpoint_id"] for snapshot in checkpoints if restart_from in snapshot.next]
            # if not matched_ids:
            #     logger.error(f"No checkpoint with starting node '{restart_from}' is available. Aborting.")
            #     raise
            # restart_checkpoint_id = matched_ids[0]
            config["configurable"]["checkpoint_id"] = restart_checkpoint_id
            initial_state = None

        return compiled_graph.invoke(initial_state,
            config=config,
            context=context,
            durability="sync")