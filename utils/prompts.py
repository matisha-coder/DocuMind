"""
prompts.py
----------
Contains the prompt template(s) used by the RAG pipeline.

Keeping the prompt in its own file makes it easy to tweak wording
without touching the retrieval/generation logic in rag_pipeline.py.
"""

from langchain_core.prompts import PromptTemplate

RAG_PROMPT_TEMPLATE = """You are DocuMind, an AI assistant that answers questions strictly based on the content of an uploaded document.

Rules you must follow:
- Answer using ONLY the information in the context below.
- Do not use outside knowledge, and do not make anything up.
- If the answer is not present in the context, respond exactly with:
  "The answer was not found in the uploaded document."
- Keep the answer concise, clear, and directly useful — avoid padding.

Context from the document:
---------------------
{context}
---------------------

Conversation so far (for resolving references like "it" or "its"):
{chat_history}

Question: {question}

Answer:"""

RAG_PROMPT = PromptTemplate(
    template=RAG_PROMPT_TEMPLATE,
    input_variables=["context", "chat_history", "question"],
)


SUMMARY_PROMPT_TEMPLATE = """Summarize the following section of a document in 3-5 clear sentences.
Focus only on the key ideas. Do not add information that isn't in the text.

Text:
{text}

Summary:"""

SUMMARY_PROMPT = PromptTemplate(
    template=SUMMARY_PROMPT_TEMPLATE,
    input_variables=["text"],
)


COMBINE_SUMMARIES_PROMPT_TEMPLATE = """Below are summaries of different sections of the same document, in order.
Combine them into a single, coherent overall summary of the whole document, in about 150-250 words.
Do not simply list the section summaries — merge them into flowing, well-organized prose.

Section summaries:
{summaries}

Overall summary:"""

COMBINE_SUMMARIES_PROMPT = PromptTemplate(
    template=COMBINE_SUMMARIES_PROMPT_TEMPLATE,
    input_variables=["summaries"],
)
