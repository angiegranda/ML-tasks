import gymnasium as gym 
import numpy as np
import matplotlib.pyplot as plt
import neat
import random 
import math 


def eval_genomes(genomes, config):
    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        env = gym.make(ENVIROMENT, g=9.81)
        env_obs, _ = env.reset(seed=SEED)
        total_reward = 0.0

        for _ in range(MAX_STEPS):
            output = net.activate(env_obs)
            env_obs, reward, done, truncated, _ = env.step(output)
            total_reward += reward
            if done or truncated:
                break
        env.close()
        genome.fitness = math.exp((total_reward + 2000) / 500)


def NEAT():
    config = neat.Config( 
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        CONFIG
    )

    population = neat.Population(config)
    population.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    population.add_reporter(stats)

    winner = population.run(eval_genomes, MAX_GEN)

    return winner, config, stats


def visualize(individual, config):
    env = gym.make(ENVIROMENT, g=9.81, render_mode='human')
    env_obs, _ = env.reset(seed=SEED)
    net = neat.nn.FeedForwardNetwork.create(individual, config)

    for _ in range(MAX_STEPS):
        env.render()
        output = net.activate(env_obs)
        env_obs, _, done, terminated, _ = env.step(output)
        if done or terminated:
            break
    env.close()


def plot_fitness(fitness_by_gen):
    plt.plot(fitness_by_gen)
    plt.xlabel("Generations")
    plt.ylabel("Fitness of best individual")
    plt.title(f"Performance of the best individual over generations, seed = {SEED})")
    plt.show()


### Hyperparameters 
MAX_GEN = 500
MAX_STEPS = 200
ENVIROMENT = "Pendulum-v1"
CONFIG = "Pendulum-Config"

if __name__ == "__main__":
    #for _ in range(3):
    SEED = random.randint(10, 1000)
    random.seed(SEED)
    np.random.seed(SEED)
    winner, config, stats = NEAT()
    visualize(winner, config)
    plot_fitness([gen.fitness for gen in stats.most_fit_genomes])



