import streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.llms import ollama
from langchain_ollama import ChatOllama
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACKING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "ChatBot With Ollama"



# Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Pleasee response to the user's queries"),
        ("user", "Question: {question}")
    ]
)


def generate_response(question, llm, temperature, max_toke) :
    llm = ChatOllama(model=llm)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    response = chain.invoke({"question" : question})
    return response


# Title of the app
st.title("Q&A ChatBot With Ollama")


# Sidebar for settings
st.sidebar.title("Settings")


# Drop down to select various Ollama AI models
engine = st.sidebar.selectbox("Select an Ollama AI Model", ["qwen2.5:3b", "llama3:latest", "gemma:2b"])


# Adjust response parameter 
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=300, value=150)


# Main Interface for user input
st.write("Ask any question")
user_input = st.text_input("You:")

if user_input :
    response = generate_response(user_input, engine, temperature, max_tokens)
    st.write(response)
else :
    st.write("Please provide the user input")