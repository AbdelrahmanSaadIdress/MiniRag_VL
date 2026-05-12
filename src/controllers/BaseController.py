from helpers import Settings, get_settings
import random, string, os

class BaseController:
    def __init__(self):
        self.app_settings:Settings=get_settings()
        
        self.base_dir = os.path.dirname( os.path.dirname(__file__) )
        self.files_dir = os.path.join(
            self.base_dir,
            "assets/files"
        )

    def generate_random_string(self, length:int=8):
        return "".join(random.choices(string.ascii_letters + string.digits, k=length))
    
    def get_database_path(self, db_name:str):
        db_path = os.path.join(
            self.base_dir,
            "assets",
            db_name
        )
        os.makedirs(db_path, exist_ok=True)
        return db_path