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


class GraphRelationQueryAnswerGenerationPrompt(
    PydanticPrompt[QueryConditions, GeneratedQueryAnswer]
):
    instruction: str = (
        "Generate a multi-hop query and answer based on the specified conditions (persona, themes, style, length) "
        "and the provided context. The themes contain one entity-relation-entity triple extracted from a knowledge graph, "
        "and the connecting entity (marked 'Connecting entity:'), which appears in both context segments and links them. "
        "Use the triple and the connecting entity to form a query that tests understanding "
        "of the relationships between entities across different context segments."
        "\n### Instructions:\n"
        "1. **Generate a Multi-Hop Query**: Use the provided context segments and the entity-relation triple to form a query "
        "that requires combining information from multiple segments (e.g., `<1-hop>` and `<2-hop>`). The query should "
        "directly leverage the known relationship, with the connecting entity as the link between the segments.\n"
        "2. **Generate an Answer**: Use only the content from the provided context to create a detailed and faithful answer. "
        "Avoid adding information not directly present or inferable from the given context.\n"
        "3. **Multi-Hop Context Tags**:\n"
        "   - Each context segment is tagged as `<1-hop>`, `<2-hop>`, etc.\n"
        "   - Ensure the query uses information from at least two segments and connects them through the connecting entity.\n"
        "4. **Additional Context** (if provided): If llm_context is provided, use it as guidance for "
        "what type of question to generate and how to structure the answer accordingly."
    )
    input_model: t.Type[QueryConditions] = QueryConditions
    output_model: t.Type[GeneratedQueryAnswer] = GeneratedQueryAnswer
    examples: t.List[t.Tuple[QueryConditions, GeneratedQueryAnswer]] = [
        (
            QueryConditions(
                persona=Persona(
                    name="Ecologist",
                    role_description="Studies relationships between organisms and their environments.",
                ),
                themes=[
                    "Arctic wolf — preys on — muskox",
                    "Connecting entity: muskox",
                ],
                query_style="Formal",
                query_length="Medium",
                context=[
                    "<1-hop>\n\nThe Arctic wolf is a subspecies of grey wolf native to the Canadian Arctic Archipelago. "
                    "They are highly social animals that hunt in packs, primarily targeting muskoxen and Arctic hares.",
                    "<2-hop>\n\nThe muskox is a large Arctic mammal known for its thick coat and defensive behavior. "
                    "When threatened by predators such as wolves, muskoxen form a defensive circle around their young.",
                ],
            ),
            GeneratedQueryAnswer(
                query="How does the predator-prey relationship between Arctic wolves and muskoxen influence the defensive behavior of muskox herds?",
                answer=(
                    "Arctic wolves hunt in packs and primarily target muskoxen. In response to this predation, "
                    "muskoxen have developed a defensive strategy where they form a protective circle around their young "
                    "when threatened by wolves, using their large bodies and thick coats as a barrier against attack."
                ),
            ),
        ),
    ]
