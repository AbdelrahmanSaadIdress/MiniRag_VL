from helpers import Settings, get_settings
class MongoBaseDataModel:
    def __init__(self, db_client):
        self.db_client = db_client