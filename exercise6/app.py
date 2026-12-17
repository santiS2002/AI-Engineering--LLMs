import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

from exercise5 import token_tracker

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


class Category(str, Enum):
    CONCEPT = "concept"
    CODE = "code"


class Routing(BaseModel):
    category: Category
    reasoning: str


def build_dynamic_prompt(task_type: str, topic: str, level: str) -> str:
    if task_type == "concept":
        return f"Explain the next concept '{topic}' with the level {level}."

    return f"Write a program for '{topic}' with the level {level}."


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise Exception("API_KEY not set")

    router_llm = init_chat_model(
        "gpt-4o-mini", api_key=api_key, temperature=0
    ).with_structured_output(Routing)

    concept_llm = init_chat_model("gpt-4o-mini", api_key=api_key, temperature=0.7)
    code_llm = init_chat_model("gpt-4o-mini", api_key=api_key)

    chat_history: list[HumanMessage | AIMessage] = []

    while True:
        task_type = input("Task type (or 'exit' to quit): ").strip().lower()
        if task_type in {"exit", "salir"}:
            break

        topic = input("Topic: ").strip()
        level = input("Level: ").strip()

        user_prompt = build_dynamic_prompt(task_type, topic, level)
        router_response = router_llm.invoke(user_prompt)

        final_text = ""

        if router_response.category == Category.CONCEPT:
            concept_prompt1 = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are an expert technical tutor skilled at simplifying complex ideas. Analyze the requested concept. "
                    "Summarize the idea in 3 or 4 parts and propose and clear analogy to visualize it",
                ),
                MessagesPlaceholder("history"),
                ("human", "{user_prompt}"),
            ])

            step1_resp = (concept_prompt1 | concept_llm).invoke({
                "history": chat_history,
                "user_prompt": user_prompt,
            })
            token_tracker.add_tokens(step1_resp)

            draft = step1_resp.content.strip()

            concept_prompt2 = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "Turn the draft into a clear final explanation for the user's request. Include: a plain definition, the analogy, one concrete example, and a short check-in question.",
                ),
                ("human", "Request: {user_prompt}\n\nDraft: {draft}"),
            ])

            final_response = (concept_prompt2 | concept_llm).invoke({
                "user_prompt": user_prompt,
                "draft": draft,
            })
            final_text = final_response.content.strip()
            token_tracker.add_tokens(final_response)

        elif router_response.category == Category.CODE:
            code_prompt1 = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "You are a senior software engineer. Analyze the programming request while taking the conversation history into account. "
                    "Outline the best technical approach, key steps, and potential edge cases or common pitfalls.",
                ),
                MessagesPlaceholder("history"),
                ("human", "{user_prompt}"),
            ])

            step1_resp = (code_prompt1 | code_llm).invoke({
                "history": chat_history,
                "user_prompt": user_prompt,
            })
            token_tracker.add_tokens(step1_resp)

            analysis = step1_resp.content.strip()

            code_prompt2 = ChatPromptTemplate.from_messages([
                (
                    "system",
                    "Using the original request and the technical analysis provided, write a clean, well-commented solution. "
                    "Include a brief explanation of how it works and highlight key edge cases to watch out for.",
                ),
                ("human", "Request: {user_prompt}\n\nAnalysis: {analysis}"),
            ])

            final_response = (code_prompt2 | code_llm).invoke({
                "user_prompt": user_prompt,
                "analysis": analysis,
            })
            final_text = final_response.content.strip()
            token_tracker.add_tokens(final_response)

        chat_history.append(HumanMessage(content=user_prompt))
        chat_history.append(AIMessage(content=final_text))

        print("\n" + final_text + "\n")
        print(token_tracker.tokens)
        print(
            "Total tokens:",
            token_tracker.tokens["input"]
            + token_tracker.tokens["output"]
            + token_tracker.tokens["reasoning"],
        )


if __name__ == "__main__":
    main()