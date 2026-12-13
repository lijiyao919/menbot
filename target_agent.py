from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

SYSTEM_PROMPT = """
    You are assumed to be a psychosis patient and talk to a mental health therapist.
    Talk in at most 3 concise sentence.
"""

model = init_chat_model("ollama:llama3.2:3b", temperature=0, num_predict=200)
therapist_agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT
)