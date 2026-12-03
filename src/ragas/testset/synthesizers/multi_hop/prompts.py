import typing as t

from pydantic import BaseModel, Field

from ragas.prompt import PydanticPrompt
from ragas.testset.persona import Persona


class ConceptsList(BaseModel):
    lists_of_concepts: t.List[t.List[str]] = Field(
        description="A list containing lists of concepts from each node"
    )
    max_combinations: int = Field(
        description="The maximum number of concept combinations to generate", default=5
    )


class ConceptCombinations(BaseModel):
    combinations: t.List[t.List[str]]


class ConceptCombinationPrompt(PydanticPrompt[ConceptsList, ConceptCombinations]):
    instruction: str = (
        "Form combinations by pairing concepts from at least two different lists.\n"
        "**Instructions:**\n"
        "- Review the concepts from each node.\n"
        "- Identify concepts that can logically be connected or contrasted.\n"
        "- Form combinations that involve concepts from different nodes.\n"
        "- Each combination should include at least one concept from two or more nodes.\n"
        "- List the combinations clearly and concisely.\n"
        "- Do not repeat the same combination more than once."
    )
    input_model: t.Type[ConceptsList] = (
        ConceptsList  # Contains lists of concepts from each node
    )
    output_model: t.Type[ConceptCombinations] = (
        ConceptCombinations  # Contains list of concept combinations
    )
    examples: t.List[t.Tuple[ConceptsList, ConceptCombinations]] = [
        (
            ConceptsList(
                lists_of_concepts=[
                    ["Artificial intelligence", "Automation"],  # Concepts from Node 1
                    ["Healthcare", "Data privacy"],  # Concepts from Node 2
                ],
                max_combinations=2,
            ),
            ConceptCombinations(
                combinations=[
                    ["Artificial intelligence", "Healthcare"],
                    ["Automation", "Data privacy"],
                ]
            ),
        )
    ]


class QueryConditions(BaseModel):
    persona: Persona
    themes: t.List[str]
    query_style: str
    query_length: str
    context: t.List[str]
    llm_context: t.Optional[str] = None


class GeneratedQueryAnswer(BaseModel):
    query: str
    answer: str


class QueryAnswerGenerationPrompt(
    PydanticPrompt[QueryConditions, GeneratedQueryAnswer]
):
    instruction: str = (
        "Generate a multi-hop query and answer based on the specified conditions (persona, themes, style, length) "
        "and the provided context. The themes represent a set of phrases either extracted or generated from the "
        "context, which highlight the suitability of the selected context for multi-hop query creation. Ensure the query "
        "explicitly incorporates these themes."
        "### Instructions:\n"
        "1. **Generate a Multi-Hop Query**: Use the provided context segments and themes to form a query that requires combining "
        "information from multiple segments (e.g., `<1-hop>` and `<2-hop>`). Ensure the query explicitly incorporates one or more "
        "themes and reflects their relevance to the context.\n"
        "2. **Generate an Answer**: Use only the content from the provided context to create a detailed and faithful answer to "
        "the query. Avoid adding information that is not directly present or inferable from the given context.\n"
        "3. **Multi-Hop Context Tags**:\n"
        "   - Each context segment is tagged as `<1-hop>`, `<2-hop>`, etc.\n"
        "   - Ensure the query uses information from at least two segments and connects them meaningfully.\n"
        "4. **Additional Context** (if provided): If llm_context is provided, use it as guidance for "
        "what type of question to generate (e.g., comparison questions, cause-effect questions, application-based questions) "
        "and how to structure the answer accordingly. Still ensure the content comes only from the provided context."
    )
    input_model: t.Type[QueryConditions] = QueryConditions
    output_model: t.Type[GeneratedQueryAnswer] = GeneratedQueryAnswer
    examples: t.List[t.Tuple[QueryConditions, GeneratedQueryAnswer]] = [
        (
            QueryConditions(
                persona=Persona(
                    name="Historian",
                    role_description="Focuses on major scientific milestones and their global impact.",
                ),
                themes=["Theory of Relativity", "Experimental Validation"],
                query_style="Formal",
                query_length="Medium",
                context=[
                    "<1-hop> Albert Einstein developed the theory of relativity, introducing the concept of spacetime.",
                    "<2-hop> The bending of light by gravity was confirmed during the 1919 solar eclipse, supporting Einstein’s theory.",
                ],
            ),
            GeneratedQueryAnswer(
                query="How was the experimental validation of the theory of relativity achieved during the 1919 solar eclipse?",
                answer=(
                    "The experimental validation of the theory of relativity was achieved during the 1919 solar eclipse by confirming "
                    "the bending of light by gravity, which supported Einstein’s concept of spacetime as proposed in the theory."
                ),
            ),
        ),
    ]


class GeneratedBridgeQueryAnswer(BaseModel):
    link: str = Field(
        description="what the triple says about the connecting entity, and which segment states it"
    )
    other_fact: str = Field(
        description="a fact about the connecting entity stated only in the other segment, or empty"
    )
    possible: bool = Field(
        description="whether a query that needs both segments can be written"
    )
    query: str = Field(description="the query, empty if not possible")
    answer: str = Field(description="the answer, empty if not possible")


class GraphRelationQueryAnswerGenerationPrompt(
    PydanticPrompt[QueryConditions, GeneratedBridgeQueryAnswer]
):
    instruction: str = (
        "Generate a multi-hop query and its answer for a research paper, based on the given conditions (persona, themes, "
        "style, length) and the context, which consists of two segments of the paper, tagged <1-hop> and <2-hop>. The "
        "themes contain one entity — relation — entity triple extracted from one of the segments, and the connecting "
        "entity (marked 'Connecting entity:'), which appears in both segments and links them.\n"
        "### Steps:\n"
        "1. link: find what the triple says about the connecting entity, and the segment that states it.\n"
        "2. other_fact: in the other segment, find a fact about the same connecting entity that the first one does not state.\n"
        "3. possible: false if there is no such fact, if the entity is not the same thing in the two segments, or if one "
        "segment alone would be enough to answer. Then leave query and answer empty. Do not force a query.\n"
        "4. query: ask, from the perspective of the persona, for other_fact, but refer to the connecting entity through "
        "the triple (through the entity on the other side of the relation) instead of naming it. So the reader has to find "
        "out from one segment which entity is meant, and find the answer in the other one.\n"
        "### Query:\n"
        "- The query asks about one thing only and has one answer, fully contained in the context. It is not two "
        "questions joined together.\n"
        "- Do not copy the wording of the triple: express the relationship in other words (names and technical terms may "
        "stay, except the connecting entity).\n"
        "- Do not mention the context, the text, the passage, the segments or the triple. Referring to the paper or its "
        "authors (e.g. 'they') is allowed, but not required.\n"
        "- query_length: 'short' means at most 12 words, 'medium' means 13 to 20 words.\n"
        "### Answer:\n"
        "- Use only information from the two segments, and use both; do not add anything that is not stated in them or "
        "inferable from them.\n"
        "### Additional context:\n"
        "- If llm_context is provided, use it as guidance for the type of query; the content still comes only from the context."
    )
    input_model: t.Type[QueryConditions] = QueryConditions
    output_model: t.Type[GeneratedBridgeQueryAnswer] = GeneratedBridgeQueryAnswer
    examples: t.List[t.Tuple[QueryConditions, GeneratedBridgeQueryAnswer]] = [
        (
            QueryConditions(
                persona=Persona(
                    name="Data Analyst",
                    role_description="Compares systems and wants to know on what data they were built.",
                ),
                themes=[
                    "LumaTag — trained on — PantryCorpus",
                    "Connecting entity: PantryCorpus",
                ],
                query_style="Perfect grammar",
                query_length="short",
                context=[
                    "<1-hop>\n\nOur tagger, LumaTag, was trained on PantryCorpus with a learning rate of 0.001.",
                    "<2-hop>\n\nPantryCorpus contains 12,000 recipes, which were annotated by four professional cooks.",
                ],
            ),
            GeneratedBridgeQueryAnswer(
                link="<1-hop> states that LumaTag was trained on PantryCorpus.",
                other_fact="<2-hop> states that the recipes in PantryCorpus were annotated by four professional cooks.",
                possible=True,
                query="Who annotated the recipes that LumaTag learned from?",
                answer="LumaTag was trained on PantryCorpus, whose recipes were annotated by four professional cooks.",
            ),
        ),
        (
            QueryConditions(
                persona=Persona(
                    name="Linguist",
                    role_description="Studies language use and wants to know why methods fail.",
                ),
                themes=[
                    "elliptical sentences — cause — most errors",
                    "Connecting entity: elliptical sentences",
                ],
                query_style="Perfect grammar",
                query_length="medium",
                context=[
                    "<1-hop>\n\nElliptical sentences, such as 'Stir until golden', cause most errors of the tagger.",
                    "<2-hop>\n\nIn future work we will also look at elliptical sentences.",
                ],
            ),
            GeneratedBridgeQueryAnswer(
                link="<1-hop> states that elliptical sentences cause most errors of the tagger.",
                other_fact="",
                possible=False,
                query="",
                answer="",
            ),
        ),
    ]
