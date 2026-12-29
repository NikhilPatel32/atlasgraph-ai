import logging

from app.db.neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


CONSTRAINTS = [
    """
    CREATE CONSTRAINT document_id_unique IF NOT EXISTS
    FOR (d:Document)
    REQUIRE d.id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT document_hash_unique IF NOT EXISTS
    FOR (d:Document)
    REQUIRE d.content_hash IS UNIQUE
    """,
    """
    CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS
    FOR (c:Chunk)
    REQUIRE c.id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT entity_id_unique IF NOT EXISTS
    FOR (e:Entity)
    REQUIRE e.id IS UNIQUE
    """,
    """
    CREATE CONSTRAINT fact_id_unique IF NOT EXISTS
    FOR (f:Fact)
    REQUIRE f.id IS UNIQUE
    """,
]


INDEXES = [
    """
    CREATE INDEX entity_normalized_name IF NOT EXISTS
    FOR (e:Entity)
    ON (e.normalized_name)
    """,
    """
    CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS
    FOR (e:Entity)
    ON EACH [e.name, e.normalized_name]
    """,
]


VECTOR_INDEX = """
CREATE VECTOR INDEX chunk_embeddings IF NOT EXISTS
FOR (c:Chunk)
ON (c.embedding)
OPTIONS {
    indexConfig: {
        `vector.dimensions`: $dimension,
        `vector.similarity_function`: 'cosine'
    }
}
"""


def initialize_schema(client: Neo4jClient, embedding_dimension: int) -> None:

    logger.info("Initializing Neo4j schema")

    for constraint in CONSTRAINTS:

        client.query(constraint)

    for index in INDEXES:

        client.query(index)

    client.query(VECTOR_INDEX, {"dimension": embedding_dimension})

    client.query("CALL db.awaitIndexes(60)")

    logger.info("Neo4j schema initialization completed")
