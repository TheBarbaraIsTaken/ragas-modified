from __future__ import annotations

import logging
import random
import typing as t
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from ragas.dataset_schema import SingleTurnSample
from ragas.prompt import PydanticPrompt
from ragas.testset.graph import KnowledgeGraph, Node, Relationship
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.base import QueryLength, QueryStyle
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

MAX_RELATIONS_PER_NODE = 10


class SingleHopGraphRelationScenario(SingleHopScenario):
    """Single-hop scenario that also carries the properties of the triple it is based on."""

    relation: t.Dict[str, t.Any]


@dataclass
class SingleHopGraphRelationQuerySynthesizer(SingleHopQuerySynthesizer):
    """Synthesize single-hop queries from graph_relation self edges (edge_kind "self").

    A self edge is a triple in the chunk it was extracted from. The theme is only the triple
    ("head — relation — tail"); nodes and triples are sampled at random. The sample records the chunk id
    (reference_context_ids) and the triple (reference_relation).
    """

    name: str = "single_hop_graph_relation_query_synthesizer"
    relation_type: str = "graph_relation"
    edge_kind: str = "self"
    max_relations_per_node: int = MAX_RELATIONS_PER_NODE
    styles: t.List[QueryStyle] = field(default_factory=lambda: list(QueryStyle))
    lengths: t.List[QueryLength] = field(default_factory=lambda: list(QueryLength))
    theme_persona_matching_prompt: PydanticPrompt = field(
        default_factory=ThemesPersonasMatchingPrompt
    )
    generate_query_reference_prompt: PydanticPrompt = field(
        default_factory=GraphRelationQueryAnswerGenerationPrompt
    )

    def _relations_by_node(
        self, knowledge_graph: KnowledgeGraph
    ) -> t.Dict[Node, t.List[Relationship]]:
        by_node: t.Dict[Node, t.List[Relationship]] = defaultdict(list)
        for rel in knowledge_graph.relationships:
            if (
                rel.type == self.relation_type
                and rel.properties.get("edge_kind") == self.edge_kind
                and rel.source.type.name == "CHUNK"
            ):
                by_node[rel.source].append(rel)
        return dict(by_node)

    def get_node_clusters(self, knowledge_graph: KnowledgeGraph) -> t.List[Node]:
        """Return the chunks that have at least one self edge."""
        result = list(self._relations_by_node(knowledge_graph))
        logger.info("found %d nodes with graph relations", len(result))
        return result

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph: KnowledgeGraph,
        persona_list: t.List[Persona],
        callbacks: Callbacks,
    ) -> t.List[SingleHopGraphRelationScenario]:
        """
        1. Group the self edges by chunk; go through the chunks in random order
        2. Sample triples of the chunk, match personas to them
        3. Sample (triple, persona, style, length) combinations
        """
        node_relations = self._relations_by_node(knowledge_graph)
        if not node_relations:
            raise ValueError(
                f"No {self.relation_type} relationships with edge_kind "
                f"'{self.edge_kind}' found in the knowledge graph."
            )

        samples_per_node = int(np.ceil(n / len(node_relations)))
        scenarios: t.List[SingleHopGraphRelationScenario] = []

        for node in random.sample(list(node_relations), len(node_relations)):
            if len(scenarios) >= n:
                break
            by_theme: t.Dict[str, Relationship] = {}
            for rel in node_relations[node]:
                theme = self._theme(rel.properties)
                if theme:
                    by_theme.setdefault(theme, rel)
            themes = random.sample(
                list(by_theme), min(len(by_theme), self.max_relations_per_node)
            )
            if not themes:
                continue

            persona_concepts = await self.theme_persona_matching_prompt.generate(
                data=ThemesPersonasInput(themes=themes, personas=persona_list),
                llm=self.llm,
                callbacks=callbacks,
            )
            # the model may return persona names that do not exist
            names = {p.name for p in persona_list}
            mapping = {k: v for k, v in persona_concepts.mapping.items() if k in names}
            combinations = self.prepare_combinations(
                node,
                themes,
                personas=persona_list,
                persona_concepts=mapping,
            )
            for combination in combinations:
                # no persona matched: a random one, so that no triple is lost because of the personas
                combination["personas"] = combination["personas"] or persona_list
                combination["styles"] = self.styles
                combination["lengths"] = self.lengths
            for s in self.sample_combinations(combinations, samples_per_node):
                scenarios.append(
                    SingleHopGraphRelationScenario(
                        nodes=s.nodes,
                        term=s.term,
                        persona=s.persona,
                        style=s.style,
                        length=s.length,
                        relation=by_theme[s.term].properties,
                    )
                )

        return scenarios[:n]

    async def _generate_sample(
        self, scenario: SingleHopScenario, callbacks: Callbacks
    ) -> SingleTurnSample:
        sample = await super()._generate_sample(scenario, callbacks)
        if isinstance(scenario, SingleHopGraphRelationScenario):
            sample.reference_context_ids = [
                node.properties.get("chunk_id", str(node.id)) for node in scenario.nodes
            ]
            sample.reference_relation = scenario.relation
        return sample

    @staticmethod
    def _theme(properties: t.Dict[str, t.Any]) -> str:
        """ "head — relation — tail", or "" if one of them is missing."""
        parts = [
            properties.get(k, "") for k in ("source_entity", "relation", "target_entity")
        ]
        return " — ".join(parts) if all(parts) else ""
