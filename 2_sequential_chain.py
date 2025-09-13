from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers import StrOutputParser
import os

# Load environment variables first
load_dotenv()

# Configure LangSmith
os.environ["LANGCHAIN_PROJECT"] = "Sequential LLM App"
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
# Make sure to set LANGCHAIN_API_KEY in your environment or .env file

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}", input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text \n {text}",
    input_variables=["text"],
)

model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser


config: RunnableConfig = {
    "run_name": "Sequential Chain",
    "tags": ["llm app", "report generation", "summarization"],
    "metadata": {"model": "gemini-2.0-flash"},
}

result = chain.invoke({"topic": "Unemployment in India"}, config=config)

print(result)
