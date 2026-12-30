from pydantic import BaseModel, ConfigDict, Field, field_validator


class RAGRequest(BaseModel):

    question: str = Field(min_length=1, max_length=1000)

    top_k: int = Field(default=3, ge=1, le=5)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty")

        return value


class RetrievedChunk(BaseModel):

    chunk_id: str
    document_id: str
    filename: str

    page: int | None = None

    text: str
    score: float


class Citation(RetrievedChunk):
    source_id: str


class Claim(BaseModel):

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)

    source_ids: list[str] = Field(min_length=1, max_length=5)


class AnswerDraft(BaseModel):

    model_config = ConfigDict(extra="forbid")

    claims: list[Claim] = Field(max_length=8)


class TokenUsage(BaseModel):

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class RAGResponse(BaseModel):

    question: str
    mode: str = "vector"

    answer: str
    answerable: bool

    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]

    retrieval_ms: float
    generation_ms: float
    total_ms: float

    token_usage: TokenUsage
