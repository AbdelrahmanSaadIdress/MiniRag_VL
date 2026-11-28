from .GraphDBEnums import GraphDBEnums
from .providers import Neo4jProvider


class GraphDBProviderFactory:
    def __init__(self, config):
        self.config = config

    def create(self, provider_name: str = GraphDBEnums.NEO4J.value):
        if (provider_name or "").upper() == GraphDBEnums.NEO4J.value:
            if not self.config.NEO4J_PASSWORD:
                raise ValueError("NEO4J_PASSWORD is not set")
            return Neo4jProvider(
                uri=self.config.NEO4J_URI,
                user=self.config.NEO4J_USER,
                password=self.config.NEO4J_PASSWORD,
                database=self.config.NEO4J_DATABASE,
            )
        raise ValueError(f"Unsupported graph database provider: {provider_name}")