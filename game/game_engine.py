import json
from pathlib import Path

GAME_DIR = Path(__file__).resolve().parent
MISSIONS_FILE = GAME_DIR / "missions.json"


def load_game_data():
    with open(MISSIONS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def init_game_state():
    return {
        "started": False,
        "completed": False,
        "current_index": 0,
        "score": 0,
        "answers": [],
        "feedback": "",
    }


def submit_answer(state, missions, selected_index):
    mission = missions[state["current_index"]]
    correct = selected_index == mission["correct_index"]

    if correct:
        state["score"] += mission["points"]
        state["feedback"] = f"✅ Correct! +{mission['points']} points. {mission['explanation']}"
    else:
        state["feedback"] = (
            f"❌ Not quite. The correct answer is: "
            f"{mission['choices'][mission['correct_index']]}. {mission['explanation']}"
        )

    state["answers"].append({"mission": mission["name"], "correct": correct})

    if state["current_index"] + 1 < len(missions):
        state["current_index"] += 1
    else:
        state["completed"] = True

    return state


def reset_game_state():
    return init_game_state()