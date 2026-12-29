import logging
from typing import Any

from neo4j import GraphDatabase, RoutingControl

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Neo4jClient:

    def __init__(self, config: Settings):

        self.database = config.neo4j_database

        self._driver = GraphDatabase.driver(
            config.neo4j_uri,
            auth=(config.neo4j_username, config.neo4j_password.get_secret_value()),
            max_connection_pool_size=20,
            connection_timeout=5.0,
            connection_acquisition_timeout=10.0,
            max_transaction_retry_time=5.0,
        )

    def verify_connection(self) -> None:

        self._driver.verify_connectivity()

        logger.info("Neo4j connectivity verified")

    def query(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
        *,
        read_only: bool = False
    ) -> list[dict[str, Any]]:

        routing = RoutingControl.READ if read_only else RoutingControl.WRITE

        records, summary, keys = self._driver.execute_query(
            cypher,
            parameters_=parameters or {},
            database_=self.database,
            routing_=routing,
        )

        return [record.data() for record in records]

    def ping(self) -> bool:

        result = self.query("RETURN 1 AS ok", read_only=True)

        return bool(result and result[0]["ok"] == 1)

    def close(self) -> None:

        self._driver.close()

        logger.info("Neo4j driver closed")
