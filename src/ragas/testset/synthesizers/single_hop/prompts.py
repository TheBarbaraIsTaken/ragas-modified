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
        "Generate a single-hop query and its answer for a research paper, based on the given conditions (persona, term, "
        "style, length) and the context, which is a part of the paper. The term is an entity — relation — entity triple "
        "extracted from the context.\n"
        "### Query:\n"
        "- Ask, from the perspective of the persona, about the relationship that the triple expresses.\n"
        "- The query asks about one thing only and has one answer, fully contained in the context.\n"
        "- Do not copy the wording of the triple: express the relationship in other words (names and technical terms may stay).\n"
        "- Do not mention the context, the text, the passage, the segments or the triple. Referring to the paper or its "
        "authors (e.g. 'they') is allowed, but not required.\n"
        "- query_length: 'short' means at most 8 words, 'medium' means 9 to 15 words.\n"
        "### Answer:\n"
        "- Use only information from the context; do not add anything that is not stated in it or inferable from it.\n"
        "### Additional context:\n"
        "- If llm_context is provided, use it as guidance for the type of query; the content still comes only from the context."
    )
    input_model: t.Type[QueryCondition] = QueryCondition
    output_model: t.Type[GeneratedQueryAnswer] = GeneratedQueryAnswer
    examples: t.List[t.Tuple[QueryCondition, GeneratedQueryAnswer]] = [
        (
            QueryCondition(
                persona=Persona(
                    name="Data Analyst",
                    role_description="Compares systems and wants to know on what data they were built.",
                ),
                term="LumaTag — trained on — 12,000 annotated recipes",
                query_style="Perfect grammar",
                query_length="short",
                context="LumaTag is a sequence tagger for cooking instructions. We trained it on 12,000 annotated recipes "
                "collected from three community websites, and held out 1,500 recipes for testing.",
            ),
            GeneratedQueryAnswer(
                query="How many recipes was LumaTag trained on?",
                answer="LumaTag was trained on 12,000 annotated recipes.",
            ),
        ),
        (
            QueryCondition(
                persona=Persona(
                    name="Linguist",
                    role_description="Studies language use and wants to know why methods fail.",
                ),
                term="elliptical sentences — cause — most errors of the tagger",
                query_style="Perfect grammar",
                query_length="medium",
                context="An error analysis shows that elliptical sentences, such as 'Stir until golden', cause most errors "
                "of the tagger, because the ingredient they refer to is missing.",
            ),
            GeneratedQueryAnswer(
                query="Why does their system make the most mistakes on elliptical sentences?",
                answer="Because the ingredient that an elliptical sentence refers to is missing from it.",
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
