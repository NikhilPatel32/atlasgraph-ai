from fastapi import APIRouter, HTTPException, Request

from app.schemas.rag import RAGRequest, RAGResponse, RetrievedChunk

from app.services.llm import LLMError
from app.services.rag import RAGService

router = APIRouter(prefix="/api/rag", tags=["RAG"])


@router.post("/retrieve", response_model=list[RetrievedChunk])
def retrieve(payload: RAGRequest, request: Request):

    service: RAGService = request.app.state.rag_service

    return service.retriever.search(question=payload.question, top_k=payload.top_k)


@router.post("/ask", response_model=RAGResponse)
def ask(payload: RAGRequest, request: Request):

    service: RAGService = request.app.state.rag_service

    try:

        return service.ask(question=payload.question, top_k=payload.top_k)

    except LLMError as exc:

        raise HTTPException(
            status_code=502, detail="Unable to generate a validated answer"
        ) from exc
