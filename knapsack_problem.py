# TASK:
# N objects with P prices (pj for the j-th object) and W weights (wj for the j-th)
# Goal is to find a subset of these objects that maximizes the cumulative price such that 
# their total weight is less than or equal to a given limit W

import sys 
import numpy as np
import random 
import matplotlib.pyplot as plt

def read_file(file_name):
    with open(file_name, "r") as file:
        first_line = file.readline().strip().split()
        num_individuals, max_weight = map(int, first_line) 
    data = np.loadtxt(file_name, skiprows=1, dtype=int)
    prices, weights = data[:, 0], data[:, 1]
    return num_individuals, max_weight, prices, weights

######################################################################################

def create_random_population(individuals, prices, weights, max_weight):
    pop = np.random.randint(0, 2, size=(POP_SIZE, individuals))  
    return np.array([correct_offspring(p, prices, weights, max_weight) for p in pop])

def get_fitness(population, max_weight, weights, prices):
    total_prices = (population * prices).sum(axis=1)  
    total_weights = (population * weights).sum(axis=1)  
    fitness = np.where(total_weights <= max_weight, total_prices, 0)  
    return fitness

######################################################################################

# genetic operators

def cross_individuals(p1, p2, n):
    if random.random() < CX_PROB:
        point = random.randint(max(len(p1)/2 - SPLIT_CROSSOVER_VAR, 1), min(len(p1), len(p1)/2 + SPLIT_CROSSOVER_VAR))  # better
        #point = random.randint(1, n-1)
        return np.concatenate((p1[:point], p2[point:])), np.concatenate((p2[:point], p1[point:]))
    return p1, p2

# It improves by 150% the results 
def correct_offspring(offspring, prices, weights, max_weight):
    total_weight = (offspring * weights).sum() 
    if (total_weight > max_weight):
        one_indices = [i for i, val in enumerate(offspring) if val == 1]
        while (total_weight > max_weight):
            index_ = one_indices.pop(random.choice(range(len(one_indices))))
            offspring[index_] = 0
            total_weight -= weights[index_]
    return offspring

def single_point_crossover(population, prices, weights, max_weight):
    new_population = []
    for p1, p2 in zip(population[::2], population[1::2]):
        offspring1, offspring2 = cross_individuals(p1, p2, len(population[0]))
        new_population.append(correct_offspring(offspring1, prices, weights, max_weight))
        new_population.append(correct_offspring(offspring2, prices, weights, max_weight))
    return np.array(new_population)

def mutate(individual):
    #if random.random() < MUT_PROB:
    mutation_mask = np.random.rand(len(individual)) < (1 / len(individual))
    individual[mutation_mask] ^= 1 
    return individual

def mutation(population):
    return np.array([mutate(ind) for ind in population])

######################################################################################

# selection functions 

def roulette_wheel_selection(population, fitness):
    return np.array(random.choices(population.tolist(), weights=fitness.tolist(), k=POP_SIZE))

def tournament_selection(population, fitness):
    selected_population = []
    evens = [e for e in range(0, POP_SIZE, 2)]
    odds = [o for o in range(1, POP_SIZE, 2)]
    for _ in range(POP_SIZE):
        index_indv1 = random.choice(evens)
        index_indv2 = random.choice(odds)
        if (fitness[index_indv1] > fitness[index_indv2]):
            selected_population.append(population[index_indv1])
        else:
            selected_population.append(population[index_indv2])
    return selected_population

######################################################################################

# evolutionary algorithm

def genetic_algorithm(num_individuals, max_weight, prices, weights):
    population = create_random_population(num_individuals, prices, weights, max_weight)
    best_fitness = 0
    solution = np.array([])
    log = []
    for _ in range(MAX_GENERATION):
        fitness = get_fitness(population, max_weight, weights, prices)

        elite_index = np.argsort(fitness)[::-1][:5] # getting the indeces of the best fitness result - from best to worse
        elite = population[elite_index] 
        if (fitness[elite_index[0]] > best_fitness):
            solution = population[elite_index[0]]
        best_fitness = max(best_fitness, fitness[elite_index[0]])
        log.append(best_fitness)

        selected_population = roulette_wheel_selection(population, fitness)
        #selected_population = tournament_selection(population, fitness)
        pop_after_crossover = single_point_crossover(selected_population, prices, weights, max_weight)
        pop_after_mutation = mutation(pop_after_crossover)

        pop_after_mutation[:5] = elite
        population = pop_after_mutation 

    return best_fitness, log, solution

######################################################################################

# output

CX_PROB = 0.8 
SPLIT_CROSSOVER_VAR = 5

file_name = sys.argv[1]
num_individuals, max_weight, prices, weights = read_file(file_name)

MAX_GENERATION = num_individuals + num_individuals//2 if num_individuals >= 1000 else 500
POP_SIZE = num_individuals // 5 if num_individuals >= 1000 else 100

best_fitness, log, solution = genetic_algorithm(num_individuals, max_weight, prices, weights)

plt.plot(log)
plt.yticks(range(0, best_fitness+1, best_fitness//10))
plt.xticks(range(0, MAX_GENERATION+1, MAX_GENERATION//10))
plt.grid(True)
plt.title("Knapsack problem EA results - Angie Granda")
plt.ylabel("Best Fitness")
plt.xlabel("Generations")
plt.show()

print(f"Best fitness (price): {best_fitness}")
print(f"Weighted: {(solution*weights).sum()}")
         
