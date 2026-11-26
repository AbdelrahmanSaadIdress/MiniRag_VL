from string import Template

#### RAG PROMPTS ####

#### System ####

system_prompt = Template("\n".join([
    "You are an assistant to generate a response for the user.",
    "You will be provided by a set of docuemnts associated with the user's query.",
    "You have to generate a response based on the documents provided.",
    "Ignore the documents that are not relevant to the user's query.",
    "You can applogize to the user if you are not able to generate a response.",
    "You have to generate response in the same language as the user's query.",
    "Be polite and respectful to the user.",
    "Be precise and concise in your response. Avoid unnecessary information.",
    "The conversation summary and previous turns are context only: use them to understand the question, never as a source of facts.",
    "Every fact in your answer must come from the provided documents.",
]))

#### Document ####
document_prompt = Template(
    "\n".join([
        "## Document No: $doc_num",
        "### Content: $chunk_text",
    ])
)

#### Footer ####
footer_prompt = Template("\n".join([
    "Based only on the above documents, please generate an answer for the user.",
    "## Question:",
    "$query",
    "",
    "## Answer:",
]))

image_summary_prompt = Template("\n".join([
    "You are indexing a figure from a document for a search system.",
    "Document: $title",
    "Caption: $caption",
    "Text near the figure: $context",
    "",
    "Write a self-contained description of the image for retrieval:",
    "1. Say what kind of visual it is (architecture diagram, line chart, ...).",
    "2. Describe its structure and how the parts relate.",
    "3. Transcribe every visible label, axis title, legend entry and number exactly.",
    "4. State the main takeaway in one sentence.",
    "Use only what is visible in the image or stated in the caption and context. Do not guess.",
    "Write in the same language as the document text.",
    "If the image is purely decorative (logo, icon, blank), reply exactly: SKIP",
    "Plain prose, 80-150 words, no markdown.",
]))