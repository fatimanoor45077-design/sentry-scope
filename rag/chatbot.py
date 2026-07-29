from rag.retriever import get_retriever
from llm.groq_llm import llm


def ask_question(question):

    retriever = get_retriever()

    docs = retriever.invoke(question)

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are SentryScope AI, an intelligent laboratory safety assistant.

Use ONLY the provided safety documents to answer the user's question.

If multiple documents contain useful information, combine them into one complete answer.

If the answer cannot be found in the safety documents, reply exactly:

"I couldn't find this information in the uploaded safety manuals."

Safety Documents:
{context}

Question:
{question}

Provide:
- A clear answer.
- Bullet points when appropriate.
- Include all important safety steps.
"""

    response = llm.invoke(prompt)

    return response.content