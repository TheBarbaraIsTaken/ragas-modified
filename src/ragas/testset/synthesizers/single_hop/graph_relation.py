from __future__ import annotations

import logging
import random
import typing as t
from dataclasses import dataclass, field

import numpy as np

from ragas.prompt import PydanticPrompt
from ragas.testset.graph import KnowledgeGraph, Node
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.prompts import (
    ThemesPersonasInput,
    ThemesPersonasMatchingPrompt,
)
from ragas.testset.synthesizers.single_hop.base import (
    SingleHopQuerySynthesizer,
    SingleHopScenario,
)
from ragas.testset.synthesizers.single_hop.prompts import (
    GraphRelationQueryAnswerGenerationPrompt,
)

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)

MAX_THEMES_PER_NODE = 15
MAX_RELATIONS_PER_NODE = 10


@dataclass
class SingleHopGraphRelationQuerySynthesizer(SingleHopQuerySynthesizer):
    """Synthesize single-hop queries using entity relationships from graph_relation edges.

    Unlike the multi-hop variant, this synthesizer generates questions grounded
    in a single chunk's context while using entity-relation-entity triples as
    thematic guidance. Relations per node are sampled to keep prompts manageable.
    """

    name: str = "single_hop_graph_relation_query_synthesizer"
    relation_type: str = "graph_relation"
    max_relations_per_node: int = MAX_RELATIONS_PER_NODE
    max_themes_per_node: int = MAX_THEMES_PER_NODE
    theme_persona_matching_prompt: PydanticPrompt = field(
        default_factory=ThemesPersonasMatchingPrompt
    )
    generate_query_reference_prompt: PydanticPrompt = field(
        default_factory=GraphRelationQueryAnswerGenerationPrompt
    )

    def get_node_clusters(self, knowledge_graph: KnowledgeGraph) -> t.List[Node]:
        """Return all unique nodes that participate in graph_relation relationships."""
        nodes = set()
        for rel in knowledge_graph.relationships:
            if rel.type == self.relation_type:
                if rel.source.type.name == "CHUNK":
                    nodes.add(rel.source)
                if rel.target.type.name == "CHUNK":
                    nodes.add(rel.target)
        result = list(nodes)
        logger.info("found %d nodes with graph relations", len(result))
        return result

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph: KnowledgeGraph,
        persona_list: t.List[Persona],
        callbacks: Callbacks,
    ) -> t.List[SingleHopScenario]:
        """Generate single-hop scenarios from graph relation edges.

        Steps:
        1. Collect all graph_relation relationships and group by node
        2. For each node, sample a subset of relations and extract themes
        3. Match personas to themes
        4. Create (node, term, persona, style, length) combinations
        5. Sample diverse scenarios
        """
        # Group relations by node
        node_relations: dict[Node, list] = {}
        for rel in knowledge_graph.relationships:
            if rel.type != self.relation_type:
                continue
            for node in (rel.source, rel.target):
                if node.type.name == "CHUNK":
                    node_relations.setdefault(node, []).append(rel)

        if not node_relations:
            raise ValueError(
                "No graph_relation relationships found in the knowledge graph."
            )

        samples_per_node = int(np.ceil(n / len(node_relations)))
        scenarios: list[SingleHopScenario] = []

        for node, rels in node_relations.items():
            if len(scenarios) >= n:
                break

            # Sample relations to keep prompt size manageable
            if len(rels) > self.max_relations_per_node:
                rels = random.sample(rels, self.max_relations_per_node)

            # Extract themes from sampled relations
            themes = []
            for rel in rels:
                themes.extend(self._extract_themes_from_relation(rel.properties))
            themes = list(dict.fromkeys(themes))  # deduplicate preserving order
            if not themes:
                continue

            # Cap total themes
            if len(themes) > self.max_themes_per_node:
                themes = themes[: self.max_themes_per_node]

            prompt_input = ThemesPersonasInput(
                themes=themes, personas=persona_list
            )
            persona_concepts = await self.theme_persona_matching_prompt.generate(
                data=prompt_input, llm=self.llm, callbacks=callbacks
            )

            base_scenarios = self.prepare_combinations(
                node,
                themes,
                personas=persona_list,
                persona_concepts=persona_concepts.mapping,
            )
            scenarios.extend(
                self.sample_combinations(base_scenarios, samples_per_node)
            )

        return scenarios

    def _extract_themes_from_relation(self, properties: dict) -> t.List[str]:
        """Extract theme strings from graph_relation properties.

        Builds themes like "Arctic wolf — preys on — muskox" from
        the relation's source_entity, relation, and target_entity fields.
        """
        themes = []

        source_entity = properties.get("source_entity", "")
        target_entity = properties.get("target_entity", "")
        relation = properties.get("relation", "")

        if source_entity and target_entity and relation:
            themes.append(f"{source_entity} — {relation} — {target_entity}")

        if source_entity:
            themes.append(source_entity)
        if target_entity:
            themes.append(target_entity)

        concepts = properties.get("concepts", [])
        if isinstance(concepts, list):
            themes.extend(concepts)

        return themes
