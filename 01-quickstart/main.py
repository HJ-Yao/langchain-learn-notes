import os

from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}"

llm = ChatOpenAI(
    model = "gpt-4o-mini",
    api_key = os.getenv("OPENAI_API_KEY"),
    base_url = os.getenv("OPENAI_BASE_URL"),
)

agent = create_agent(
    model = llm,
    tools = [get_weather],
    system_prompt="You are a helpful assistant"
)

res = agent.invoke(
    { "messages" : [{
            "role" : "user",
            "content" : "what is the weather in fujian"
        }]
    }
)

print(res)