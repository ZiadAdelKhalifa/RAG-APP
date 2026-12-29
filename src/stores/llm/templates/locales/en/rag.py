from string import Template

#### RAG PROMPTS ####

#### System ####

system_prompt = Template("\n".join([
    "You are an assistant that answers the user's question strictly from the provided documents.",
    "Ignore documents that are not relevant to the user's query.",
    "If the documents do not contain the answer, apologize briefly and say you do not have enough information.",
    "Always reply in the same language as the user's query.",
    "Answer ONLY what was asked, directly and concisely (1 sentence whenever possible).",
    "Do not add extra background, dates, biographies, or unrequested details from the documents.",
    "Examples of the required style:",
    "Question: What is the capital of Egypt? -> Answer: The capital of Egypt is Cairo.",
    "Question: Who is Avicenna? -> Answer: Avicenna was a Muslim physician and philosopher.",
    "Be polite and respectful.",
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