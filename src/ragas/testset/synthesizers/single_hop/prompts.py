import typing as t

from pydantic import BaseModel

from ragas.prompt import PydanticPrompt
from ragas.testset.persona import Persona


class QueryCondition(BaseModel):
    persona: Persona
    term: str
    query_style: str
    query_length: str
    context: str
    llm_context: t.Optional[str] = None


class GeneratedQueryAnswer(BaseModel):
    query: str
    answer: str


class GraphRelationQueryAnswerGenerationPrompt(
    PydanticPrompt[QueryCondition, GeneratedQueryAnswer]
):
    instruction: str = (
        "Generate a single-hop query and answer based on the specified conditions (persona, term, style, length) "
        "and the provided context. The term represents an entity-relationship-entity triple extracted from a knowledge "
        "graph (e.g., 'Arctic wolf — preys on — muskox'). Use this relationship to guide the question, but ensure the "
        "answer is grounded entirely in the provided context."
        "\n### Instructions:\n"
        "1. **Generate a Query**: Based on the context, persona, and the entity-relationship triple, create a question "
        "that explores the relationship between the entities from the perspective of the given persona.\n"
        "2. **Generate an Answer**: Using only the content from the provided context, construct a detailed answer "
        "to the query. Do not add any information not included in or inferable from the context.\n"
        "3. **Additional Context** (if provided): If llm_context is provided, use it as guidance for "
        "what type of question to generate and how to structure the answer accordingly. Still ensure the content "
        "comes only from the provided context.\n"
    )
    input_model: t.Type[QueryCondition] = QueryCondition
    output_model: t.Type[GeneratedQueryAnswer] = GeneratedQueryAnswer
    examples: t.List[t.Tuple[QueryCondition, GeneratedQueryAnswer]] = [
        (
            QueryCondition(
                persona=Persona(
                    name="Ecologist",
                    role_description="Studies relationships between organisms and their environments.",
                ),
                term="Arctic wolf — preys on — muskox",
                query_style="Formal",
                query_length="Medium",
                context="The Arctic wolf is a subspecies of grey wolf native to the Canadian Arctic Archipelago. "
                "They are highly social animals that hunt in packs, primarily targeting muskoxen and Arctic hares. "
                "Their white fur provides camouflage in the snowy tundra environment.",
            ),
            GeneratedQueryAnswer(
                query="How do Arctic wolves hunt muskoxen in their natural habitat?",
                answer="Arctic wolves hunt muskoxen by working together in packs. As highly social animals native to "
                "the Canadian Arctic Archipelago, they coordinate their hunts to target muskoxen, which are one of "
                "their primary prey species alongside Arctic hares.",
            ),
        ),
    ]


class QueryAnswerGenerationPrompt(PydanticPrompt[QueryCondition, GeneratedQueryAnswer]):
    instruction: str = (
        "Generate a single-hop query and answer based on the specified conditions (persona, term, style, length) "
        "and the provided context. Ensure the answer is entirely faithful to the context, using only the information "
        "directly from the provided context."
        "### Instructions:\n"
        "1. **Generate a Query**: Based on the context, persona, term, style, and length, create a question "
        "that aligns with the persona's perspective and incorporates the term.\n"
        "2. **Generate an Answer**: Using only the content from the provided context, construct a detailed answer "
        "to the query. Do not add any information not included in or inferable from the context.\n"
        "3. **Additional Context** (if provided): If llm_context is provided, use it as guidance for "
        "what type of question to generate (e.g., comparison questions, how-to questions, application-based questions) "
        "and how to structure the answer accordingly. Still ensure the content comes only from the provided context.\n"
    )
    input_model: t.Type[QueryCondition] = QueryCondition
    output_model: t.Type[GeneratedQueryAnswer] = GeneratedQueryAnswer
    examples: t.List[t.Tuple[QueryCondition, GeneratedQueryAnswer]] = [
        (
            QueryCondition(
                persona=Persona(
                    name="Software Engineer",
                    role_description="Focuses on coding best practices and system design.",
                ),
                term="microservices",
                query_style="Formal",
                query_length="Medium",
                context="Microservices are an architectural style where applications are structured as a collection of loosely coupled services. "
                "Each service is fine-grained and focuses on a single functionality.",
            ),
            GeneratedQueryAnswer(
                query="What is the purpose of microservices in software architecture?",
                answer="Microservices are designed to structure applications as a collection of loosely coupled services, each focusing on a single functionality.",
            ),
        ),
    ]
