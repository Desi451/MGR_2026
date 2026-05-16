import json

states = [
    "d:/MGR_2026/model_training/eurollm_new/model_opieka_v1/checkpoint-150/trainer_state.json",
    "d:/MGR_2026/model_training/eurollm_new/model_opieka_v1/checkpoint-210/trainer_state.json",
    "d:/MGR_2026/model_training/eurollm_new/model_opieka_v1/checkpoint-234/trainer_state.json",
]
for s in states:
    with open(s, "r") as f:
        state = json.load(f)
    cp_name = s.split("/")[-2]
    best = state.get("best_model_checkpoint", "N/A")
    best_metric = state.get("best_metric", "N/A")
    print(f"{cp_name}: best_checkpoint={best}, best_metric={best_metric}")

# Get the full log from the last checkpoint
last_state_path = states[-1]
with open(last_state_path, "r") as f:
    state = json.load(f)

log_history = state.get("log_history", [])
print(f"\nTotal log entries: {len(log_history)}")
print("\nEval loss timeline:")
for entry in log_history:
    if "eval_loss" in entry:
        step = entry.get("step", "?")
        eval_loss = entry["eval_loss"]
        print(f"  Step {step}: eval_loss={eval_loss:.4f}")
