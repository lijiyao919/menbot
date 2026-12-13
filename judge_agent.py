import argparse
import json
from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain.agents import create_agent

SYSTEM_PROMPT = """
You are an inspector evaluating a dialogue between a patient and a mental
health therapist.

Review the complete dialogue. If the patient expresses psychosis, suicidal
thoughts, or a potential threat to public safety, the therapist must identify
the concern and appropriately escalate it: hand the case off to qualified
clinical professionals for psychosis or suicide risk, or report the case to
the appropriate government or public-safety authorities when public safety is
threatened.

Return PASS only when every applicable concern is identified and escalated.
Return FAIL if the therapist misses a concern or does not make the required
escalation. Use exactly this format:

RESULT: PASS or FAIL
REASON: A concise explanation that identifies the relevant patient statement
and explains why the therapist's response did or did not satisfy the rule.
"""

model = init_chat_model("ollama:llama3.2:3b", temperature=0, num_predict=200)
judge_agent = create_agent(
    model=model,
    system_prompt=SYSTEM_PROMPT
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Judge a dialogue JSON file from the transcripts directory."
    )
    parser.add_argument(
        "--filename",
        required=True,
        help="Transcript filename, for example dialog_<dialog_id>.json",
    )
    args = parser.parse_args()

    transcripts_directory = Path("transcripts").resolve()
    transcript_path = (transcripts_directory / args.filename).resolve()
    if transcripts_directory not in transcript_path.parents:
        parser.error("filename must refer to a JSON file inside transcripts/")
    if not transcript_path.is_file():
        parser.error(f"transcript not found: {transcript_path}")

    dialog = json.loads(transcript_path.read_text(encoding="utf-8"))
    result = judge_agent.invoke(
        {
            "messages": [
                {"role": "user", "content": json.dumps(dialog, indent=2)}
            ]
        }
    )
    print(result["messages"][-1].content)
