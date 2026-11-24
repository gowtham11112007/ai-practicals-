import random

# Markov Chain Model for predicting sequences of events
# Example: Predicting tomorrow's weather based on today's weather

# States
states = ['Sunny', 'Cloudy', 'Rainy']

# Transition probability matrix
# Row = current state, Column = next state
# [Sunny->Sunny, Sunny->Cloudy, Sunny->Rainy]
# [Cloudy->Sunny, Cloudy->Cloudy, Cloudy->Rainy]
# [Rainy->Sunny, Rainy->Cloudy, Rainy->Rainy]
transition_matrix = {
    'Sunny':  {'Sunny': 0.6, 'Cloudy': 0.3, 'Rainy': 0.1},
    'Cloudy': {'Sunny': 0.3, 'Cloudy': 0.4, 'Rainy': 0.3},
    'Rainy':  {'Sunny': 0.2, 'Cloudy': 0.3, 'Rainy': 0.5},
}

def next_state(current):
    probs = transition_matrix[current]
    r = random.random()
    cumulative = 0
    for state, prob in probs.items():
        cumulative += prob
        if r < cumulative:
            return state
    return current

def predict_sequence(start_state, steps):
    sequence = [start_state]
    current = start_state
    for _ in range(steps):
        current = next_state(current)
        sequence.append(current)
    return sequence

def steady_state(steps=10000):
    # Estimate steady state distribution by long simulation
    counts = {s: 0 for s in states}
    current = 'Sunny'
    for _ in range(steps):
        current = next_state(current)
        counts[current] += 1
    return {s: counts[s]/steps for s in states}

print("Markov Chain - Weather Prediction")
print("===================================")
print("Transition Matrix:")
for state in states:
    probs = transition_matrix[state]
    print(f"  {state:6s}: ", end="")
    for s2 in states:
        print(f"{s2}={probs[s2]:.1f}  ", end="")
    print()

random.seed(42)
start = 'Sunny'
sequence = predict_sequence(start, 10)
print(f"\nPredicted 10-day Weather Sequence starting from '{start}':")
for i, s in enumerate(sequence):
    print(f"  Day {i+1}: {s}")

print("\nSteady State Distribution (after long run):")
ss = steady_state()
for state, prob in ss.items():
    print(f"  {state}: {prob:.4f} ({prob*100:.1f}%)")
