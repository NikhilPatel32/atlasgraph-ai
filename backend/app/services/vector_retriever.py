from app.db.neo4j_client import Neo4jClient
from app.services.embeddings import EmbeddingService
from app.schemas.rag import RetrievedChunk


class VectorRetriever:

    def __init__(self, client: Neo4jClient, embedding_service: EmbeddingService):

        self.client = client
        self.embedding_service = embedding_service

    def search(self, question: str, top_k: int = 3) -> list[RetrievedChunk]:

        if not 1 <= top_k <= 5:
            raise ValueError("top_k must be between 1 and 5")

        # Step 1: Generate query embedding
        query_vector = self.embedding_service.embed_query(question)

        # Step 2: Search vector index
        records = self.client.query(
            """
            CALL db.index.vector.queryNodes(
                'chunk_embeddings',
                $top_k,
                $query_vector
            )

            YIELD node AS chunk, score

            MATCH (d:Document)-[:HAS_CHUNK]->(chunk)

            RETURN
                chunk.id AS chunk_id,
                d.id AS document_id,
                d.filename AS filename,
                chunk.page AS page,
                chunk.text AS text,
                score

            ORDER BY score DESC, chunk_id
            """,
            {"top_k": top_k, "query_vector": query_vector},
            read_only=True,
        )

        # Step 3: Convert results into typed objects
        return [RetrievedChunk.model_validate(record) for record in records]
