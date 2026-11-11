import os
import re

from .BaseController import BaseController
from .ProjectController import ProjectController
from models.enums.ResponseEnums import ResponseSignal

class DataController(BaseController):
    def __init__(self):
        super().__init__()
        self.size_conversion_factor = 1024*1024  # from MB to Bytes
    
    def validate_uploaded_file(self, file):
        file_type = file.content_type
        file_size = file.size

        allowed_types = self.app_settings.FILE_ALLOWED_TYPES
        max_size = self.app_settings.FILE_MAX_SIZE * self.size_conversion_factor

        if allowed_types and file_type not in allowed_types:
            return False, ResponseSignal.FILE_TYPE_NOT_SUPPORTED
        
        if file_size > max_size:
            return False, ResponseSignal.FILE_SIZE_EXCEEDED
        
        return True, ResponseSignal.FILE_VALIDATED_SUCCESS    
    
    def generate_unique_file_name(self, orig_file_name: str) -> str:
        random_key = self.generate_random_string()
        cleaned_file_name = self.get_clean_file_name(orig_file_name=orig_file_name)
        return f"{random_key}_{cleaned_file_name}"

    def get_clean_file_name(self, orig_file_name: str):
        # replace spaces first, then drop anything except word chars and "."
        cleaned_file_name = orig_file_name.strip().replace(" ", "_")
        return re.sub(r"[^\w.]", "", cleaned_file_name)
