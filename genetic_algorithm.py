import random

# Genetic Algorithm to optimize a simple mathematical function
# Goal: maximize f(x) = -(x^2) + 10, best answer is x=0 giving f(x)=10

def fitness(x):
    return -(x ** 2) + 10

def create_population(size, low=-10, high=10):
    return [random.uniform(low, high) for _ in range(size)]

def select_parents(population):
    # Tournament selection: pick 2 best out of 3 random individuals
    t1 = random.sample(population, 3)
    t2 = random.sample(population, 3)
    parent1 = max(t1, key=fitness)
    parent2 = max(t2, key=fitness)
    return parent1, parent2

def crossover(parent1, parent2):
    # Blend crossover: child is average of both parents
    alpha = random.random()
    child = alpha * parent1 + (1 - alpha) * parent2
    return child

def mutate(individual, mutation_rate=0.1):
    if random.random() < mutation_rate:
        individual += random.uniform(-1, 1)
    return individual

def genetic_algorithm(pop_size=20, generations=50):
    population = create_population(pop_size)

    print("Genetic Algorithm - Maximizing f(x) = -(x^2) + 10")
    print("====================================================")

    for gen in range(generations):
        new_population = []
        for _ in range(pop_size):
            p1, p2 = select_parents(population)
            child = crossover(p1, p2)
            child = mutate(child)
            new_population.append(child)
        population = new_population

        best = max(population, key=fitness)
        if gen % 10 == 0 or gen == generations - 1:
            print(f"  Generation {gen+1}: Best x = {best:.4f}, f(x) = {fitness(best):.4f}")

    best_individual = max(population, key=fitness)
    print(f"\nBest Solution Found:")
    print(f"  x = {best_individual:.4f}")
    print(f"  f(x) = {fitness(best_individual):.4f}")

genetic_algorithm()
