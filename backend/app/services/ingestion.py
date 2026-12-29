import hashlib
from uuid import uuid4

from app.db.neo4j_client import Neo4jClient
from app.services.chunker import Chunker
from app.services.document_parser import DocumentParseError, parse_document
from app.services.embeddings import EmbeddingService

MAX_CHUNKS = 300


class IngestionService:

    def __init__(
        self, client: Neo4jClient, chunker: Chunker, embedding_service: EmbeddingService
    ):

        self.client = client
        self.chunker = chunker
        self.embedding_service = embedding_service

    def ingest(self, filename: str, content: bytes) -> dict:

        content_hash = hashlib.sha256(content).hexdigest()

        existing = self.find_document(content_hash)

        if existing:
            return {**existing, "status": "duplicate"}

        pages = parse_document(filename, content)

        chunks = self.chunker.split(pages)

        if not chunks:
            raise DocumentParseError("No valid chunks generated")

        if len(chunks) > MAX_CHUNKS:
            raise DocumentParseError("Document exceeds maximum chunk limit")

        texts = [chunk.text for chunk in chunks]

        vectors = self.embedding_service.embed_documents(texts)

        if len(vectors) != len(chunks):
            raise RuntimeError("Embedding count does not match chunk count")

        document_id = str(uuid4())

        chunk_records = []

        for chunk, vector in zip(chunks, vectors):

            chunk_records.append(
                {
                    "id": f"{document_id}:{chunk.index}",
                    "index": chunk.index,
                    "page": chunk.page_number,
                    "text": chunk.text,
                    "token_count": chunk.token_count,
                    "embedding": vector,
                }
            )

        records = self.client.query(
            """
            MERGE (d:Document {
                content_hash: $content_hash
            })

            ON CREATE SET
                d.id = $document_id,
                d.filename = $filename,
                d.created_at = toString(datetime()),
                d.chunk_count = size($chunks),
                d.embedding_model = $embedding_model

            WITH d, d.id = $document_id AS created

            FOREACH (
                chunk IN
                CASE WHEN created
                    THEN $chunks
                    ELSE []
                END |

                MERGE (c:Chunk {id: chunk.id})

                ON CREATE SET
                    c.index = chunk.index,
                    c.page = chunk.page,
                    c.text = chunk.text,
                    c.token_count = chunk.token_count,
                    c.embedding = chunk.embedding

                MERGE (d)-[:HAS_CHUNK]->(c)
            )

            RETURN
                d.id AS document_id,
                d.filename AS filename,
                d.chunk_count AS chunk_count,
                created
            """,
            {
                "document_id": document_id,
                "filename": filename,
                "content_hash": content_hash,
                "embedding_model": (self.embedding_service.model_name),
                "chunks": chunk_records,
            },
        )

        result = records[0]
        created = result.pop("created")

        return {**result, "status": ("indexed" if created else "duplicate")}

    def find_document(self, content_hash: str) -> dict | None:

        records = self.client.query(
            """
            MATCH (d:Document {
                content_hash: $content_hash
            })

            RETURN
                d.id AS document_id,
                d.filename AS filename,
                d.chunk_count AS chunk_count
            """,
            {"content_hash": content_hash},
            read_only=True,
        )

        return records[0] if records else None

    def list_documents(self) -> list[dict]:

        return self.client.query(
            """
            MATCH (d:Document)

            RETURN
                d.id AS document_id,
                d.filename AS filename,
                d.chunk_count AS chunk_count,
                d.created_at AS created_at

            ORDER BY d.created_at DESC

            LIMIT 100
            """,
            read_only=True,
        )
