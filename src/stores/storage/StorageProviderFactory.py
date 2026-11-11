from .StorageEnums import StorageEnums
from .providers import LocalStorageProvider, S3StorageProvider
from controllers.BaseController import BaseController


class StorageProviderFactory:
    def __init__(self, config):
        self.config = config
        self.base_controller = BaseController()

    def create(self, provider_name: str):
        provider_name = (provider_name or "").upper()

        if provider_name == StorageEnums.LOCAL.value:
            return LocalStorageProvider(base_dir=self.base_controller.files_dir)

        if provider_name == StorageEnums.S3.value:
            required = ["S3_ENDPOINT_URL", "S3_ACCESS_KEY", "S3_SECRET_KEY", "S3_BUCKET"]
            missing = [name for name in required if not getattr(self.config, name)]
            if missing:
                raise ValueError(f"Missing S3 settings: {', '.join(missing)}")

            return S3StorageProvider(
                endpoint_url=self.config.S3_ENDPOINT_URL,
                access_key=self.config.S3_ACCESS_KEY,
                secret_key=self.config.S3_SECRET_KEY,
                bucket=self.config.S3_BUCKET,
                region=self.config.S3_REGION,
            )

        raise ValueError(f"Unsupported storage backend: {provider_name}")