import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from neo4j.exceptions import DriverError, Neo4jError

from app.core.config import settings

from app.db.neo4j_client import Neo4jClient
from app.db.schema import initialize_schema

from app.services.chunker import Chunker
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionService
from app.services.llm import LLMClient
from app.services.vector_retriever import VectorRetriever
from app.services.rag import RAGService

from app.routes.documents import router as documents_router
from app.routes.rag import router as rag_router

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting AtlasGraph AI")

    client = Neo4jClient(settings)
    llm = None

    try:

        client.verify_connection()

        initialize_schema(
            client=client, embedding_dimension=settings.embedding_dimension
        )

        embedding_service = EmbeddingService(
            model_name=settings.embedding_model, dimension=settings.embedding_dimension
        )

        chunker = Chunker(
            model_name=settings.embedding_model, chunk_size=300, overlap=50
        )

        ingestion_service = IngestionService(
            client=client, chunker=chunker, embedding_service=embedding_service
        )

        llm = LLMClient(
            api_key=settings.groq_api_key.get_secret_value(), model=settings.groq_model
        )

        vector_retriever = VectorRetriever(
            client=client, embedding_service=embedding_service
        )

        rag_service = RAGService(retriever=vector_retriever, llm=llm)

        app.state.neo4j = client
        app.state.embedding_service = embedding_service
        app.state.ingestion_service = ingestion_service
        app.state.llm = llm
        app.state.rag_service = rag_service

        logger.info("Application startup completed")

        yield

    finally:

        try:
            if llm is not None:
                llm.close()
        finally:
            client.close()

        logger.info("Application shutdown completed")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
    description=(
        "Hybrid knowledge graph and vector retrieval "
        "platform for multi-hop question answering."
    ),
)

app.include_router(documents_router)
app.include_router(rag_router)


@app.get("/")
def root():

    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "message": "AtlasGraph AI is running",
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "environment": settings.app_env,
        "version": settings.app_version,
    }


@app.get("/ready")
def readiness_check(request: Request):

    client: Neo4jClient = request.app.state.neo4j

    try:

        if not client.ping():
            raise HTTPException(status_code=503, detail="Database is not ready")

    except (DriverError, Neo4jError):

        logger.exception("Database readiness check failed")

        raise HTTPException(status_code=503, detail="Database is unavailable")

    return {"status": "ready", "database": "connected"}
