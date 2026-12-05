from dotenv import load_dotenv

load_dotenv()

from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
from langchain_tavily import TavilySearch

from typing import List
from pydantic import BaseModel, Field

class Source(BaseModel):
    """The sources used by agent to answer the question."""
    url: str = Field(description="The URL of the source.")
class AgentResponse(BaseModel):
    """The response from the agent."""
    answer: str = Field(description="The answer to the question.")
    sources: List[Source] = Field(description="The sources used by the agent to answer the question.")

tavily_client = TavilyClient()

def search(query: str) -> str:
    """
    Tool that searches the web for a given query and returns the results.
    Args:
        query (str): The search query.
    Returns:
        str: The search results.
    """
    print(f"Searching for: {query}")
    return tavily_client.search(query=query)


def main():
    print("Hello from langchain-course!")

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0)
    # tools = [TavilySearch()]
    tools = [search]
    agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

    response = agent.invoke({"messages":[HumanMessage(content="Search for the latest news on AI")]})
    print(response)

if __name__ == "__main__":
    main()
