import random
import math

# Genetic Algorithm to evolve a Neural Network for XOR problem
# Each individual = a set of weights for a 2-2-1 neural network

def sigmoid(x):
    try:
        return 1 / (1 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

# XOR dataset
XOR_inputs  = [(0,0), (0,1), (1,0), (1,1)]
XOR_outputs = [0,     1,     1,     0    ]

# Network: 2 inputs -> 2 hidden -> 1 output
# Weights: W1(2x2)=4, b1(2)=2, W2(2x1)=2, b2(1)=1 --> 9 genes total
GENE_SIZE = 9

def decode(genes):
    W1 = [[genes[0], genes[1]], [genes[2], genes[3]]]
    b1 = [genes[4], genes[5]]
    W2 = [genes[6], genes[7]]
    b2 = genes[8]
    return W1, b1, W2, b2

def forward(genes, x):
    W1, b1, W2, b2 = decode(genes)
    # Hidden layer
    h = [sigmoid(W1[j][0]*x[0] + W1[j][1]*x[1] + b1[j]) for j in range(2)]
    # Output layer
    out = sigmoid(W2[0]*h[0] + W2[1]*h[1] + b2)
    return out

def fitness(genes):
    total_error = 0
    for inp, expected in zip(XOR_inputs, XOR_outputs):
        pred = forward(genes, inp)
        total_error += (expected - pred) ** 2
    return 1 / (1 + total_error)  # higher = better

def create_individual():
    return [random.uniform(-2, 2) for _ in range(GENE_SIZE)]

def crossover(parent1, parent2):
    point = random.randint(1, GENE_SIZE - 1)
    return parent1[:point] + parent2[point:]

def mutate(individual, rate=0.15):
    return [g + random.uniform(-0.5, 0.5) if random.random() < rate else g for g in individual]

def select(population):
    # Tournament selection
    t = random.sample(population, 4)
    return max(t, key=fitness)

# GA Parameters
POP_SIZE   = 50
GENERATIONS= 200

population = [create_individual() for _ in range(POP_SIZE)]

print("Genetic Algorithm to Evolve a Neural Network (XOR Problem)")
print("============================================================")
print("Network: 2 inputs -> 2 hidden -> 1 output")
print(f"Population: {POP_SIZE} | Generations: {GENERATIONS}\n")

for gen in range(GENERATIONS):
    new_pop = []
    for _ in range(POP_SIZE):
        p1 = select(population)
        p2 = select(population)
        child = crossover(p1, p2)
        child = mutate(child)
        new_pop.append(child)
    population = new_pop

    best = max(population, key=fitness)
    if gen % 50 == 0 or gen == GENERATIONS - 1:
        print(f"  Generation {gen+1:3d}: Best Fitness = {fitness(best):.6f}")

best_individual = max(population, key=fitness)
print(f"\nBest Neural Network Found (Fitness={fitness(best_individual):.6f}):")
print("XOR Truth Table Verification:")
for inp, expected in zip(XOR_inputs, XOR_outputs):
    pred = forward(best_individual, inp)
    pred_class = 1 if pred >= 0.5 else 0
    status = "✓" if pred_class == expected else "✗"
    print(f"  {inp[0]} XOR {inp[1]} = {expected} | Predicted={pred_class} (raw={pred:.4f}) {status}")
