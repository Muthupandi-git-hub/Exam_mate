
from openai import OpenAI
from dotenv import load_dotenv
import os

from retriever import load_documents
from test_embedding import create_embedding
from similarity import cosine_similarity

load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

documents = load_documents()

document_embeddings = {}

for filename, content in documents.items():
    document_embeddings[filename] = create_embedding(content)

print("=" * 50)
print("       EXAMMATE - ONLINE EXAM AI ASSISTANT")
print("=" * 50)

while True:

    question = input("\nAsk your question: ").strip()

    if question.lower() == "quit":
        print("\nThank you for using EXAMMATE!")
        break

    if not question:
        print("Please enter a question.")
        continue

    question_embedding = create_embedding(question)

    scored_docs = []

    for filename, embedding in document_embeddings.items():

        score = cosine_similarity(
            question_embedding,
            embedding
        )

        scored_docs.append((score, filename))

    scored_docs.sort(reverse=True)

    top_documents = scored_docs[:2]

    if not top_documents or top_documents[0][0] <= 0:
        print("\nSorry, this information is not available in my examination knowledge base.")
        continue

    context = ""

    for score, filename in top_documents:

        context += f"\nDocument: {filename}\n"
        context += documents[filename]
        context += "\n\n"

    prompt = f"""
You are EXAMMATE, an Online Examination AI Assistant.

Answer the user's question using only the following information.

If the answer is not available in the provided information,
reply exactly:

Sorry, this information is not available in my examination knowledge base.

Do not use outside knowledge.

Knowledge:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    print("\nEXAMMATE:", answer)

    print("\nSources:")

    for score, filename in top_documents:
        print(filename)
