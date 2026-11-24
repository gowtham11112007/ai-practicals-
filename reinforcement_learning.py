import random

# Reinforcement Learning - Q-Learning for a simple grid game
# Agent learns to navigate a 4x4 grid from Start(0,0) to Goal(3,3)
# Grid: 0=free, -1=obstacle, 10=goal

GRID_SIZE = 4
START = (0, 0)
GOAL  = (3, 3)

# Reward grid
def get_reward(state):
    if state == GOAL:
        return 10
    row, col = state
    if row < 0 or row >= GRID_SIZE or col < 0 or col >= GRID_SIZE:
        return -5
    return -1  # small penalty for each step

# Actions: up, down, left, right
ACTIONS = [(-1,0), (1,0), (0,-1), (0,1)]
ACTION_NAMES = ['Up', 'Down', 'Left', 'Right']

def is_valid(state):
    r, c = state
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE

# Q-table: state -> action values
Q = {}
for r in range(GRID_SIZE):
    for c in range(GRID_SIZE):
        Q[(r,c)] = [0.0] * len(ACTIONS)

# Q-learning parameters
alpha   = 0.8   # learning rate
gamma   = 0.9   # discount factor
epsilon = 0.3   # exploration rate
episodes= 500

for episode in range(episodes):
    state = START
    for _ in range(50):  # max steps per episode
        if state == GOAL:
            break
        # Epsilon-greedy action selection
        if random.random() < epsilon:
            action_idx = random.randint(0, len(ACTIONS)-1)
        else:
            action_idx = Q[state].index(max(Q[state]))

        dr, dc = ACTIONS[action_idx]
        next_state = (state[0]+dr, state[1]+dc)

        if not is_valid(next_state):
            next_state = state  # stay if wall

        reward = get_reward(next_state)
        best_next = max(Q[next_state]) if next_state != GOAL else 0

        # Q-value update
        Q[state][action_idx] += alpha * (reward + gamma * best_next - Q[state][action_idx])
        state = next_state

print("Reinforcement Learning - Q-Learning")
print("=====================================")
print(f"Grid: {GRID_SIZE}x{GRID_SIZE} | Start: {START} | Goal: {GOAL}")
print(f"Training complete after {episodes} episodes\n")

# Show learned path
print("Learned Path from Start to Goal:")
state = START
path = [state]
visited = set()
for _ in range(20):
    if state == GOAL:
        break
    if state in visited:
        print("  (loop detected, stopping)")
        break
    visited.add(state)
    action_idx = Q[state].index(max(Q[state]))
    dr, dc = ACTIONS[action_idx]
    next_state = (state[0]+dr, state[1]+dc)
    if not is_valid(next_state):
        break
    print(f"  {state} --{ACTION_NAMES[action_idx]}--> {next_state}")
    path.append(next_state)
    state = next_state

print(f"\nPath length: {len(path)} steps")
print(f"Reached goal: {state == GOAL}")
