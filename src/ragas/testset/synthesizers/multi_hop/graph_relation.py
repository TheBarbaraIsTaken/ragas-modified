from __future__ import annotations

import logging
import random
import typing as t
from dataclasses import dataclass, field

import numpy as np

from ragas.dataset_schema import SingleTurnSample
from ragas.prompt import PydanticPrompt
from ragas.testset.graph import KnowledgeGraph, Node, Relationship
from ragas.testset.persona import Persona
from ragas.testset.synthesizers.base import QueryLength, QueryStyle
from ragas.testset.synthesizers.multi_hop.base import (
    MultiHopQuerySynthesizer,
    MultiHopScenario,
)
from ragas.testset.synthesizers.multi_hop.prompts import (
    GraphRelationQueryAnswerGenerationPrompt,
    QueryConditions,
)
from ragas.testset.synthesizers.prompts import (
    ThemesPersonasInput,
    ThemesPersonasMatchingPrompt,
)

if t.TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks

logger = logging.getLogger(__name__)


class MultiHopGraphRelationScenario(MultiHopScenario):
    """Multi-hop scenario that also carries the properties of the triple it is based on."""

    relation: t.Dict[str, t.Any]
    relation_id: str


@dataclass
class MultiHopGraphRelationQuerySynthesizer(MultiHopQuerySynthesizer):
    """Synthesize multi-hop queries from graph_relation cross edges (edge_kind "cross").

    A cross edge is one triple and two chunks: <1-hop> is the chunk of the head, <2-hop> the chunk of the
    tail; the connecting entity is in both. The themes are the triple and the connecting entity. Edges are
    sampled at random. The sample records the chunk ids (reference_context_ids) and the triple
    (reference_relation).

    The model may answer that no query needing both chunks is possible: then user_input and reference are empty.

    exclude: ids of edges not to use (e.g. already tried).
    within_k_only: use only the edges marked within_k (the connecting entity is in few chunks).
    """

    name: str = "multi_hop_graph_relation_query_synthesizer"
    relation_type: str = "graph_relation"
    edge_kind: str = "cross"
    within_k_only: bool = True
    exclude: t.Set[str] = field(default_factory=set)
    styles: t.List[QueryStyle] = field(default_factory=lambda: list(QueryStyle))
    lengths: t.List[QueryLength] = field(default_factory=lambda: list(QueryLength))
    theme_persona_matching_prompt: PydanticPrompt = field(
        default_factory=ThemesPersonasMatchingPrompt
    )
    generate_query_reference_prompt: PydanticPrompt = field(
        default_factory=GraphRelationQueryAnswerGenerationPrompt
    )

    def get_node_clusters(
        self, knowledge_graph: KnowledgeGraph
    ) -> t.List[t.Tuple[Node, Relationship, Node]]:
        """(head chunk, edge, tail chunk) of the usable edges; the direction is kept."""
        # not find_two_nodes_single_rel: that orders the two nodes by id, losing the direction
        clusters = [
            (rel.source, rel, rel.target)
            for rel in knowledge_graph.relationships
            if rel.type == self.relation_type
            and rel.properties.get("edge_kind") == self.edge_kind
            and (rel.properties.get("within_k") or not self.within_k_only)
            and rel.source != rel.target
            and str(rel.id) not in self.exclude
        ]
        logger.info("found %d graph relation clusters", len(clusters))
        return clusters

    async def _generate_scenarios(
        self,
        n: int,
        knowledge_graph: KnowledgeGraph,
        persona_list: t.List[Persona],
        callbacks: Callbacks,
    ) -> t.List[MultiHopGraphRelationScenario]:
        """
        1. Go through the cross edges in random order
        2. Match personas to the triple
        3. Sample (persona, style, length) combinations for the triple and its two chunks
        """
        clusters = self.get_node_clusters(knowledge_graph)
        if not clusters:
            raise ValueError(
                f"No {self.relation_type} relationships with edge_kind "
                f"'{self.edge_kind}' (within_k_only={self.within_k_only}) found in the knowledge graph."
            )

        samples_per_cluster = int(np.ceil(n / len(clusters)))
        scenarios: t.List[MultiHopGraphRelationScenario] = []

        for i in random.sample(range(len(clusters)), len(clusters)):
            if len(scenarios) >= n:
                break
            head_node, rel, tail_node = clusters[i]
            triple = self._theme(rel.properties)
            if not triple:
                continue

            persona_concepts = await self.theme_persona_matching_prompt.generate(
                data=ThemesPersonasInput(themes=[triple], personas=persona_list),
                llm=self.llm,
                callbacks=callbacks,
            )
            # the model may return persona names that do not exist
            names = {p.name for p in persona_list}
            mapping = {k: v for k, v in persona_concepts.mapping.items() if k in names}
            combinations = self.prepare_combinations(
                [head_node, tail_node],
                [[triple]],
                personas=persona_list,
                persona_item_mapping=mapping,
                property_name="entities",
            )
            for combination in combinations:
                # no persona matched: a random one, so that no triple is lost because of the personas
                combination["personas"] = combination["personas"] or persona_list
                # our chunks have no "entities" property: the edge itself says which two chunks are used
                combination["nodes"] = [head_node, tail_node]
                combination["combination"] = [triple, *self._connection(rel.properties)]
                combination["styles"] = self.styles
                combination["lengths"] = self.lengths
            for s in self.sample_diverse_combinations(
                combinations, samples_per_cluster
            ):
                scenarios.append(
                    MultiHopGraphRelationScenario(
                        nodes=s.nodes,
                        combinations=s.combinations,
                        persona=s.persona,
                        style=s.style,
                        length=s.length,
                        relation=rel.properties,
                        relation_id=str(rel.id),
                    )
                )

        return scenarios[:n]

    async def _generate_sample(
        self, scenario: MultiHopScenario, callbacks: Callbacks
    ) -> SingleTurnSample:
        if not isinstance(scenario, MultiHopGraphRelationScenario):
            raise TypeError("scenario type should be MultiHopGraphRelationScenario")
        contexts = self.make_contexts(scenario)
        response = await self.generate_query_reference_prompt.generate(
            data=QueryConditions(
                persona=scenario.persona,
                themes=scenario.combinations,
                context=contexts,
                query_length=scenario.length.value,
                query_style=scenario.style.value,
                llm_context=self.llm_context,
            ),
            llm=self.llm,
            callbacks=callbacks,
        )
        return SingleTurnSample(
            user_input=response.query if response.possible else "",
            reference=response.answer if response.possible else "",
            reference_contexts=contexts,
            reference_context_ids=[
                node.properties.get("chunk_id", str(node.id)) for node in scenario.nodes
            ],
            reference_relation={
                **scenario.relation,
                "link": response.link,
                "other_fact": response.other_fact,
                "possible": response.possible,
            },
            persona_name=scenario.persona.name,
            query_style=scenario.style.name,
            query_length=scenario.length.name,
        )

    @staticmethod
    def _theme(properties: t.Dict[str, t.Any]) -> str:
        """ "head — relation — tail", or "" if one of them is missing."""
        parts = [
            properties.get(k, "") for k in ("source_entity", "relation", "target_entity")
        ]
        return " — ".join(parts) if all(parts) else ""

    @staticmethod
    def _connection(properties: t.Dict[str, t.Any]) -> t.List[str]:
        return [
            f"Connecting entity: {e}" for e in properties.get("connecting_entities", [])
        ]
