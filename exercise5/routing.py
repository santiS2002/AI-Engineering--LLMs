import os
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from exercise5 import token_tracker

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


class TicketCategory(str, Enum):
    BUG = "bug"
    BILLING = "billing"
    GENERAL = "general"


class TicketRoute(BaseModel):
    category: TicketCategory
    reasoning: str


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise Exception("API_KEY not set")

    router_llm = init_chat_model(
        "gpt-4o-mini", api_key=api_key, temperature=0
    ).with_structured_output(TicketRoute)
    handler_llm = init_chat_model("gpt-4o-mini", api_key=api_key, temperature=0.5)

    router_prompt = ChatPromptTemplate.from_template(
        """Classify this customer support ticket into one of three categories:
- bug: errors, crashes, broken features, or unexpected technical behavior.
- billing: invoices, subscriptions, payments, refunds, or plan changes.
- general: account questions, documentation, or general product info.

Ticket: {ticket}"""
    )

    ticket = "My export button throws a 500 error whenever I select more than 500 rows."

    route: TicketRoute = (router_prompt | router_llm).invoke({"ticket": ticket})
    print(f"Route: {route.category.value} | Reason: {route.reasoning}\n")

    if route.category == TicketCategory.BUG:
        prompt = ChatPromptTemplate.from_template(
            "You are a QA and backend support engineer. Give troubleshooting steps and what logs to check for:\n{ticket}"
        )
    elif route.category == TicketCategory.BILLING:
        prompt = ChatPromptTemplate.from_template(
            "You are a billing specialist. Explain clearly how to resolve this billing inquiry:\n{ticket}"
        )
    else:
        prompt = ChatPromptTemplate.from_template(
            "You are a helpful product support assistant. Answer clearly and concisely:\n{ticket}"
        )

    response = (prompt | handler_llm).invoke({"ticket": ticket})
    token_tracker.add_tokens(response)

    print("Response:")
    print(response.content.strip())
    print("\nToken Usage:")
    print(token_tracker.tokens)
    print(
        "Total tokens:",
        token_tracker.tokens["input"]
        + token_tracker.tokens["output"]
        + token_tracker.tokens["reasoning"],
    )


if __name__ == "__main__":
    main()