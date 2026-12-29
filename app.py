
import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Streamlit page configuration
st.set_page_config(
    page_title="AI College Enquiry Chatbot",
    page_icon="🎓",
    layout="centered"
)

# Application title
st.title("🎓 AI College Enquiry Chatbot")
st.write("Welcome! Ask me anything about college.")

# Check API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Please check your .env file.")
    st.stop()

# Read college information
with open("data/college_info.txt", "r", encoding="utf-8") as file:
    college_info = file.read()

# Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    api_key=api_key
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Chat input
user_input = st.chat_input("Ask your college question...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    chat_messages = [
        SystemMessage(
            content=f"""
            You are an AI College Enquiry Assistant.

            Answer questions based on this college information:

            {college_info}

            If the answer is not available in the information,
            politely say that the information is not available.

            Give simple and clear answers.
            """
        )
    ]

    for message in st.session_state.messages[:-1]:
        if message["role"] == "user":
            chat_messages.append(
                HumanMessage(content=message["content"])
            )
        else:
            chat_messages.append(
                AIMessage(content=message["content"])
            )

    chat_messages.append(HumanMessage(content=user_input))

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = llm.invoke(chat_messages)
                st.write(response.content)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response.content
                })

            except Exception as e:
                st.error(f"Error: {e}")
