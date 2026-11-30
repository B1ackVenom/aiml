def goal_reached(env):
    return env["A"] == "Clean" and env["B"] == "Clean"

def agent_policy(env, pos):
    # Clean current room if dirty; otherwise move to the other room
    if env[pos] == "Dirty":
        return "SUCK"
    return "MOVE_RIGHT" if pos == "A" else "MOVE_LEFT"

def run_vacuum_agent(room_a, room_b, pos, verbose=True):
    env = {"A": room_a, "B": room_b}
    steps = 0

    while not goal_reached(env):
        action = agent_policy(env, pos)
        if verbose:
            print(steps, pos, env, action)
        if action == "SUCK":
            env[pos] = "Clean"
        elif action == "MOVE_RIGHT":
            pos = "B"
        elif action == "MOVE_LEFT":
            pos = "A"
        steps += 1

    if verbose:
        print("Final Environment:", env)
        print("Goal Reached:", goal_reached(env))
    return steps, goal_reached(env)

# Run detailed trace for both rooms dirty starting at A
run_vacuum_agent("Dirty", "Dirty", "A", verbose=True)

# Verify all 8 possible starting states
print("\nRoom A   Room B   Position  Steps  Goal")
for a in ["Clean", "Dirty"]:
    for b in ["Clean", "Dirty"]:
        for p in ["A", "B"]:
            steps, goal = run_vacuum_agent(a, b, p, verbose=False)
            print(f"{a:<8} {b:<8} {p:<9} {steps:<6} {goal}")
