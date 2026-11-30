actions = ["CLEAN", "MOVE", "WAIT"]
percepts = [{"dirt": 0.9}, {"dirt": 0.2}, {"dirt": 0.0}]

def utility(action, percept):
    dirt = percept["dirt"]
    if action == "CLEAN":
        return 10 * dirt
    if action == "MOVE":
        return 2
    return 1 - dirt  # WAIT

def rational_agent(percept):
    # Choose the action that maximizes expected utility
    utilities = {action: utility(action, percept) for action in actions}
    best_action = max(utilities, key=utilities.get)
    return best_action, utilities

for p in percepts:
    action, scores = rational_agent(p)
    print("Percept:", p)
    print("Utilities:", {k: round(v, 2) for k, v in scores.items()})
    print("Selected Action:", action)
    print()
