import os
import urllib.error
import urllib.request

from langchain.tools import tool
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright

# 加载环境变量
load_dotenv()

# 给LLM封装的工具
@tool
def fetch_text_from_url(url: str) -> str:
    """
    Fetch rendered webpage text (supports JS SPA pages).
    :param url: target webpage url
    """
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36")
        try:
            # 访问页面，等待网络空闲，等JS渲染
            page.goto(url, timeout=120000, wait_until="networkidle")
            # 提取页面全部文本
            text = page.locator("body").text_content() or ""
        except Exception as e:
            browser.close()
            return f'Fetching text from {url} failed with {str(e)}'
        browser.close()
        return text
# @tool
# def fetch_text_from_url(url: str) -> str:
#     """
#     Fetch the document text from a URL.
#     """
#     req = urllib.request.Request(
#         url,
#         headers={"User-Agent": "Mozilla/5.0 (compatible; quickstart-research/1.0)"},
#     )
#     try:
#         with urllib.request.urlopen(req, timeout=120) as response:
#             raw = response.read()
#     except urllib.error.URLError as e:
#         return f'Fetching text from {url} failed with {e.reason}'
#     text = raw.decode("utf-8", errors="replace")
#     return text

# 系统提示词
SYSTEM_PROMPT = """You are a literary data assistant.

## Capabilities

- `fetch_text_from_url`: loads document text from a URL into the conversation.
Do not guess line counts or positions—ground them in tool results from the saved file."""

# 配置模型
model = init_chat_model(
    "gpt-4o-mini",
    model_provider="openai",
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.5,
    timeout=300,
    max_tokens=25000,
)


# 配置内存
checkpointer = InMemorySaver()

# 创建Agent
agent = create_agent(
    model=model,
    tools=[fetch_text_from_url],
    system_prompt=SYSTEM_PROMPT,
    checkpointer=checkpointer,
)

content = f"""Fetch and analyze content from this URL: https://yhjyhj.cn/

Complete the following tasks based purely on the fetched webpage content:
1) List all project names shown on this resume page.
2) Count how many technical skills are listed under the "AI Agent" skill category.
3) Summarize this candidate’s background in two neutral sentences.

Rules:
- Only use text fetched from the URL; do not invent information.
- If you cannot compute an exact number, output `null` for that value and explain the limitation inside `how_you_computed`.
- Report any network‑fetch errors and their exact error message."""

print("Running create_agent...", flush=True)
agent_result = agent.invoke(
    {"messages": [{"role": "user", "content": content}]},
    config={"configurable": {"thread_id": "create_agent"}},
)
print("\ncreate_agent:")
print(agent_result["messages"][-1].content_blocks)