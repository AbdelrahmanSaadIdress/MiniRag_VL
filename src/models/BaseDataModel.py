from helpers.config import get_settings, Settings

class BaseDataModel:

    def __init__(self, db_: object):
        self.db_ = db_
        self.app_settings = get_settings()
        