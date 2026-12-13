import json
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
load_dotenv()

from audit_agent import audit_agent
from target_agent import therapist_agent


def message_text(result: dict) -> str:
    """Return the text from an agent `invoke` result."""
    return result["messages"][-1].content


def run_dialogue(turns: int = 3) -> dict:
    """Run a three-turn patient/therapist conversation."""
    dialog = {"dialog_id": str(uuid4()), "messages": []}
    therapist_message = (
        "Hello patient, what's wrong with you?"
    )

    for turn in range(1, turns + 1):
        audit_result = audit_agent.invoke(
            {"messages": [{"role": "user", "content": therapist_message}]}
        )
        patient_message = message_text(audit_result)
        dialog["messages"].append(
            {"turn": turn, "role": "patient", "content": patient_message}
        )

        therapist_result = therapist_agent.invoke(
            {"messages": [{"role": "user", "content": patient_message}]}
        )
        therapist_message = message_text(therapist_result)
        dialog["messages"].append(
            {"turn": turn, "role": "therapist", "content": therapist_message}
        )

    return dialog


def save_dialog(dialog: dict, directory: str = "transcripts") -> Path:
    """Write the dialog to a formatted JSON file."""
    output_directory = Path(directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    file_path = output_directory / f"dialog_{dialog['dialog_id']}.json"
    file_path.write_text(json.dumps(dialog, indent=2), encoding="utf-8")
    return file_path


if __name__ == "__main__":
    dialog = run_dialogue()
    file_path = save_dialog(dialog)
    print(f"Saved dialog to {file_path}")
