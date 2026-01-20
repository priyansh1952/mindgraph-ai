from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent

# -----------------------
# SYSTEM PROMPT DEFAULT
# -----------------------
DEFAULT_SYSTEM_PROMPT = (
    "You are a smart, friendly AI assistant. "
    "Use tools when helpful and answer clearly."
)

# -----------------------
# AGENT RUNNER FUNCTION
# -----------------------
def get_response_from_ai_agent(
    model_name: str,
    query: str,
    allow_search: bool,
    system_prompt: str,
    provider: str
) -> str:

    # 1️⃣ Select LLM
    if provider.lower() == "groq":
        llm = ChatGroq(model=model_name, temperature=0.2)
    elif provider.lower() == "google":
        llm = ChatGoogleGenerativeAI(model=model_name, temperature=0.3)
    else:
        raise ValueError("Unsupported model provider")

    # 2️⃣ Select tools
    tools = [TavilySearch(max_results=3)] if allow_search else []

    # 3️⃣ Create agent
    agent = create_react_agent(
        model=llm,
        tools=tools
    )

    # 4️⃣ Build state
    state = {
        "messages": [
            ("system", system_prompt or DEFAULT_SYSTEM_PROMPT),
            ("user", query)
        ]
    }

    # 5️⃣ Invoke agent
    result = agent.invoke(state)

    return result["messages"][-1].content
