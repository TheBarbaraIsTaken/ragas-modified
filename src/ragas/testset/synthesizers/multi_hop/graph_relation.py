from __future__ import annotations

import logging
import typing as t
from dataclasses import dataclass

import numpy as np

from ragas.prompt import PydanticPrompt
from ragas.testset.graph import KnowledgeGraph
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.multi_hop.base import (
    MultiHopQuerySynthesizer,
    MultiHopScenario,
)
from ragas.testset.synthesizers.multi_hop.prompts import (
    GraphRelationQueryAnswerGenerationPrompt,
)
from ragas.testset.synthesizers.prompts import (
    ThemesPersonasInput,
    ThemesPersonasMatchingPrompt,
)

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)


@dataclass
class MultiHopGraphRelationQuerySynthesizer(MultiHopQuerySynthesizer):
    """Synthesize multi-hop queries using explicit graph relations between entities in different chunks."""

    name: str = "multi_hop_graph_relation_query_synthesizer"
    relation_type: str = "graph_relation"
    theme_persona_matching_prompt: PydanticPrompt = ThemesPersonasMatchingPrompt()
    generate_query_reference_prompt: PydanticPrompt = (
        GraphRelationQueryAnswerGenerationPrompt()
    )

    def get_node_clusters(self, knowledge_graph: KnowledgeGraph) -> t.List[t.Tuple]:
        """Identify pairs of nodes connected by graph_relation relationships."""
        node_clusters = knowledge_graph.find_two_nodes_single_rel(
            relationship_condition=lambda rel: rel.type == self.relation_type
        )
        logger.info("found %d graph relation clusters", len(node_clusters))
        return node_clusters

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph: KnowledgeGraph,
        persona_list: t.List[Persona],
        callbacks: Callbacks,
    ) -> t.List[MultiHopScenario]:
        """
        Generate scenarios from explicit graph relations.

        Steps:
        1. Find pairs of chunks connected by graph_relation relationships
        2. For each pair, extract themes from the relation properties
           (source_entity, target_entity, relation text, concepts)
        3. Match personas to themes
        4. Create (nodes, themes, personas, style, length) combinations
        5. Sample diverse scenarios
        """
        triplets = self.get_node_clusters(knowledge_graph)

        if len(triplets) == 0:
            raise ValueError(
                "No graph_relation clusters found in the knowledge graph."
            )

        num_sample_per_cluster = int(np.ceil(n / len(triplets)))
        scenarios = []

        for triplet in triplets:
            if len(scenarios) >= n:
                break

            node_a, rel, node_b = triplet[0], triplet[1], triplet[-1]
            props = rel.properties

            # Build themes from the relation's entity-relation-entity triple
            themes = self._extract_themes_from_relation(props)
            if not themes:
                continue

            prompt_input = ThemesPersonasInput(
                themes=themes, personas=persona_list
            )
            persona_concepts = await self.theme_persona_matching_prompt.generate(
                data=prompt_input, llm=self.llm, callbacks=callbacks
            )

            # Each relation produces one combination group
            combinations = [themes]

            base_scenarios = self.prepare_combinations(
                [node_a, node_b],
                combinations,
                personas=persona_list,
                persona_item_mapping=persona_concepts.mapping,
                property_name="entities",
            )
            base_scenarios = self.sample_diverse_combinations(
                base_scenarios, num_sample_per_cluster
            )
            scenarios.extend(base_scenarios)

        return scenarios

    def _extract_themes_from_relation(
        self, properties: dict
    ) -> t.List[str]:
        """Extract theme strings from graph_relation properties.

        Builds themes like "Arctic wolf — preys on — muskox" from
        the relation's source_entity, relation, and target_entity fields.
        Also includes concepts if available.
        """
        themes = []

        source_entity = properties.get("source_entity", "")
        target_entity = properties.get("target_entity", "")
        relation = properties.get("relation", "")

        if source_entity and target_entity and relation:
            themes.append(f"{source_entity} — {relation} — {target_entity}")

        # Add individual entities as themes for broader matching
        if source_entity:
            themes.append(source_entity)
        if target_entity:
            themes.append(target_entity)

        # Add concepts if available
        concepts = properties.get("concepts", [])
        if isinstance(concepts, list):
            themes.extend(concepts)

        return themes
