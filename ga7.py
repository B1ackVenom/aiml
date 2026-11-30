import random
import matplotlib.pyplot as plt

# Maximize f(x) = x^2 for 0 <= x <= 31 (5-bit binary representation)
random.seed(42)
POP_SIZE = 6
BITS = 5
GENERATIONS = 30
MUTATION_RATE = 0.1

def create_chromosome():
    return [random.randint(0, 1) for _ in range(BITS)]

def decode(chrom):
    return int("".join(map(str, chrom)), 2)

def fitness(chrom):
    x = decode(chrom)
    return x * x

def tournament_select(pop):
    a, b = random.sample(pop, 2)
    return a if fitness(a) >= fitness(b) else b

def crossover(p1, p2):
    point = random.randint(1, BITS - 1)
    return p1[:point] + p2[point:], p2[:point] + p1[point:]

def mutate(chrom):
    return [1 - bit if random.random() < MUTATION_RATE else bit for bit in chrom]

population = [create_chromosome() for _ in range(POP_SIZE)]
best_history = []
overall_best = max(population, key=fitness)

for gen in range(GENERATIONS + 1):
    gen_best = max(population, key=fitness)
    if fitness(gen_best) > fitness(overall_best):
        overall_best = gen_best[:]
    best_history.append(fitness(gen_best))

    if gen in (0, 8, GENERATIONS):
        print(f"Gen {gen:2d} | Best x = {decode(gen_best):2d} | Fitness = {fitness(gen_best)}")

    next_pop = []
    while len(next_pop) < POP_SIZE:
        p1 = tournament_select(population)
        p2 = tournament_select(population)
        c1, c2 = crossover(p1, p2)
        next_pop.extend([mutate(c1), mutate(c2)])
    population = next_pop[:POP_SIZE]

print(f"\nBest Solution: x = {decode(overall_best)}, f(x) = {fitness(overall_best)}")

plt.plot(best_history, marker="o")
plt.xlabel("Generation")
plt.ylabel("Best Fitness f(x) = x^2")
plt.title("Genetic Algorithm Convergence")
plt.grid(True)
plt.show()
