from enum import Enum

class ProcessingEnum(Enum):

    TXT = ".txt"
    PDF = ".pdf"
    MD = ".md"
    VID = ".mp4"

    UNSTRUCTURED = "Unstructured"
    PyMuPDF = "PyMuPDF"
    