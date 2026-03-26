import robby
import random
import time

rw = robby.World(10, 10)

POPULATION_SIZE = 200
GENOME_LENGTH = 243
ACTIONS = "0123456"
CROSSOVER_RATE = 1.0
MUTATION_RATE = 0.005
STEPS_PER_SESSION = 200
SESSIONS = 100
NUM_GENERATIONS = 500
OUTPUT_FILE = "GAoutput.txt"
BEST_FILE = "bestStrategy.txt"

ACTION_MAP = {
    "0" : "MoveNorth",
    "1" : "MoveSouth",
    "2" : "MoveEast",
    "3" : "MoveWest",
    "4" : "StayPut",
    "5" : "PickUpCan", 
    "6" : "MoveRandom",
}

def randomGenome():
    return "".join(random.choice(ACTIONS) for _ in range(GENOME_LENGTH))

def randomPopulation():
    return [randomGenome() for _ in range(POPULATION_SIZE)]

def evaluateSession(genome):
    rw.distributeCans()
    rw.goto(random.randint(0, 9), random.randint(0, 9))
    total_reward = 0
    for _ in range(STEPS_PER_SESSION):
        code = rw.getPerceptCode()
        action_char = genome[code]
        reward = rw.performAction(ACTION_MAP[action_char])
        total_reward += reward
    return total_reward

def fitness(genome):
    rw.graphicsOff()
    total = sum(evaluateSession(genome) for _ in range(SESSIONS))
    return total / SESSIONS

def sortByFitness(genomes):
    tuples = [(fitness(g), g) for g in genomes]
    tuples.sort()
    return [g for (f, g) in tuples], [f for (f, g) in tuples]

def rankSelect(sortedGenomes):
    n = len(sortedGenomes)
    total_weight = n * (n + 1) // 2
    pick = random.randint(1, total_weight)
    cumulative = 0
    for i, genome in enumerate(sortedGenomes):
        cumulative += (i + 1)
        if cumulative >= pick:
            return genome
    return sortedGenomes[-1]

def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, GENOME_LENGTH - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
    else:
        child1, child2 = parent1, parent2
    return child1, child2

def mutate(genome):
    chars = list(genome)
    for i in range(len(chars)):
        if random.random() < MUTATION_RATE:
            chars[i] = random.choice(ACTIONS)
    return "".join(chars)

def runGA():
    print("Initializing population")
    population = randomPopulation()

    best_ever_genome = None
    best_ever_fitness = float("-inf")

    with open(OUTPUT_FILE, 'w') as out:
        out.write("# gen  avg_fitness  best_fitness  best_strategy\n")

        for gen in range(1, NUM_GENERATIONS + 1):
            gen_start = time.time()

            print(f"Generation {gen}: evaluating {POPULATION_SIZE} genomes", end="", flush=True)
            sortedGenomes, sortedFitness = sortByFitness(population)

            avg_fitness = sum(sortedFitness) / len(sortedFitness)
            best_fitness = sortedFitness[-1]
            best_genome = sortedGenomes[-1]

            if best_fitness > best_ever_fitness:
                best_ever_fitness = best_fitness
                best_ever_genome = best_genome

            elapsed = time.time() - gen_start
            print(f"  avg={avg_fitness:.2f}  best={best_fitness:.2f}  ({elapsed:.1f}s)")

            if gen % 10 == 0:
                out.write(f"{gen}  {avg_fitness:.4f}  {best_fitness:.4f}  {best_genome}\n")
                out.flush()
                print(f" -> Logged generation {gen} to {OUTPUT_FILE}")

            new_population = [best_genome]

            while len(new_population) < POPULATION_SIZE:
                p1 = rankSelect(sortedGenomes)
                p2 = rankSelect(sortedGenomes)
                c1, c2 = crossover(p1, p2)
                new_population.append(mutate(c1))
                if len(new_population) < POPULATION_SIZE:
                    new_population.append(mutate(c2))
            
            population = new_population

    with open(BEST_FILE, "w") as f:
        f.write(f"Best fitness: {best_ever_fitness:.4f}\n")
        f.write(f"Best strategy: {best_ever_genome}\n")
    print(f"\nBest strategy saved to {BEST_FILE}")
    print(f"Best fitness achieved: {best_ever_fitness:.4f}")

    return best_ever_genome, best_ever_fitness

if __name__ == "__main__":
    best_genome, best_fit = runGA()
    rw.graphicsOn()
    rw.demo(best_genome)