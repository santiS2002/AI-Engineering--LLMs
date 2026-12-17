import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

def main()->None:

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise Exception("API_KEY not set")

    llm = ChatOpenAI(
        model = "gpt-5.6-luna",
        api_key=api_key,
        temperature=0.7,#rigidez del model 0.7 valor intermedio
    )

    #Definicion de la estructura del prompt en cada llamada al modelo
    prompt = ChatPromptTemplate.from_messages([
        ("system","You are a helpful assistant in a console chat."),#rol y comportamiento
        MessagesPlaceholder("history"),#historial de mensajes previso, guardado en lista de objetos
        ("human","{user_input}"),#Nuevo mensaje q escribe el user
    ])#system y human son palabras fijas no se pueden modificar

    chain = prompt | llm#entregamos prompt formateado al modelo
    chat_history: list[HumanMessage | AIMessage] = []#memoria

    print("Chatbot ready. Write 'exit' to leave.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit"}:
            print("Exiting...")
            break

        response = chain.invoke(#enviamos historial a la chain
            {
                "history" : chat_history,
                "user_input" : user_input,
            }
        )

        print(f"Bot: {response.content}\n")

        #guardamos en chat_history cada mensaje
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response.content))


if __name__ == "__main__":
    main()