import os
from enum import Enum
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel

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


def add_tokens_to_session(response) -> None:
    meta = getattr(response, "usage_metadata", None) or {}
    details = meta.get("output_token_details") or {}
    st.session_state.tokens["input"] += meta.get("input_tokens", 0) or 0
    st.session_state.tokens["output"] += meta.get("output_tokens", 0) or 0
    st.session_state.tokens["reasoning"] += details.get("reasoning_tokens", 0) or 0


st.title("Concept & Code Assistant")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("API_KEY not set")
    st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "tokens" not in st.session_state:
    st.session_state.tokens = {"input": 0, "output": 0, "reasoning": 0}

router_llm = init_chat_model(
    "gpt-4o-mini", api_key=api_key, temperature=0
).with_structured_output(Routing)
concept_llm = init_chat_model("gpt-4o-mini", api_key=api_key, temperature=0.7)
code_llm = init_chat_model("gpt-4o-mini", api_key=api_key)

for msg in st.session_state.chat_history:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    st.chat_message(role).write(msg.content)

task_type = st.selectbox("Task type", ["concept", "code"])
topic = st.text_input("Topic")
level = st.text_input("Level")

if st.button("Send") and topic.strip():
    user_prompt = build_dynamic_prompt(task_type, topic.strip(), level.strip())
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
            "history": st.session_state.chat_history,
            "user_prompt": user_prompt,
        })
        add_tokens_to_session(step1_resp)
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
        add_tokens_to_session(final_response)
        final_text = final_response.content.strip()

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
            "history": st.session_state.chat_history,
            "user_prompt": user_prompt,
        })
        add_tokens_to_session(step1_resp)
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
        add_tokens_to_session(final_response)
        final_text = final_response.content.strip()

    st.session_state.chat_history.append(HumanMessage(content=user_prompt))
    st.session_state.chat_history.append(AIMessage(content=final_text))

    st.chat_message("user").write(user_prompt)
    st.chat_message("assistant").write(final_text)

    total_tokens = (
        st.session_state.tokens["input"]
        + st.session_state.tokens["output"]
        + st.session_state.tokens["reasoning"]
    )
    st.caption(
        f"Tokens (session) — Input: {st.session_state.tokens['input']} | "
        f"Output: {st.session_state.tokens['output']} | "
        f"Reasoning: {st.session_state.tokens['reasoning']} | "
        f"Total: {total_tokens}"
    )