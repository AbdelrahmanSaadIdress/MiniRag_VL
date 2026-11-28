from faster_whisper import WhisperModel
from langchain_core.documents import Document
import av
import torch

original_open = av.open
def patched_open(*args, **kwargs):
    kwargs.pop('metadata_errors', None)
    return original_open(*args, **kwargs)
av.open = patched_open

class VideoLoader:
    def __init__(self, file_path ):
        self.file_path = file_path
        whisper_model_name='base'
        whisper_model = WhisperModel(
            whisper_model_name,
            device='cuda' if torch.cuda.is_available() else 'cpu',
            # compute_type=compute_type
        )
        self.segments, _ = whisper_model.transcribe(file_path, beam_size=5)

    def load(self):
        transcript = ""
        for segment in self.segments:
            transcript += segment.text + " "
        
        return [
            Document(
                page_content=transcript.strip(),
                metadata=
                {
                    "source": self.file_path
                }
            )
        ]