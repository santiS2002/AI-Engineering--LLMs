import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
import token_tracker

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise Exception("API_KEY not set")

    llm = init_chat_model("gpt-4o-mini", api_key=api_key, temperature=0.7)

    notes = (
        "HTTP is stateless, so web applications use session cookies or tokens to track user state. "
        "REST APIs use standard methods like GET, POST, PUT, and DELETE and return JSON payloads. "
        "Rate limiting protects endpoints against excessive traffic and abuse."
    )

    extract_prompt = ChatPromptTemplate.from_template(
        "Extract the 3 most important concepts from these study notes as a concise bullet list:\n{notes}"
    )

    resp1 = (extract_prompt | llm).invoke({"notes": notes})
    token_tracker.add_tokens(resp1)
    concepts = resp1.content.strip()

    quiz_prompt = ChatPromptTemplate.from_template(
        "Create 2 short review questions with brief answers based strictly on these key concepts:\n{concepts}"
    )

    resp2 = (quiz_prompt | llm).invoke({"concepts": concepts})
    token_tracker.add_tokens(resp2)

    print("Key Concepts")
    print(concepts)
    print("\nQuestions")
    print(resp2.content.strip())
    print("\nToken Usage")
    print(token_tracker.tokens)
    print("Total tokens:",token_tracker.tokens["input"] + token_tracker.tokens["output"] + token_tracker.tokens["reasoning"])

if __name__ == "__main__":
    main()