import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from neo4j.exceptions import DriverError, Neo4jError

from app.core.config import settings
from app.db.neo4j_client import Neo4jClient
from app.db.schema import initialize_schema

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info("Starting AtlasGraph AI")

    client = Neo4jClient(settings)

    try:

        client.verify_connection()

        initialize_schema(
            client=client, embedding_dimension=settings.embedding_dimension
        )

        app.state.neo4j = client

        logger.info("Application startup completed")

        yield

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
