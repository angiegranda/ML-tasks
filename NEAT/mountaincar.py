import gymnasium as gym 
import numpy as np
import matplotlib.pyplot as plt
import neat
import random 


def eval_genomes(genomes, config):
    for genome_id, genome in genomes:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        env = gym.make(ENVIROMENT)
        env_obs, _ = env.reset(seed=SEED)
        total_reward = 0.0

        for _ in range(MAX_STEPS):
            action = np.argmax(net.activate(env_obs)) 
            env_obs, reward, done, truncated, _ = env.step(action)
            total_reward += reward 
            if done or truncated:
                break
        env.close()
        genome.fitness = total_reward 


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
    env = gym.make(ENVIROMENT, render_mode='human')
    env_obs, _ = env.reset(seed=SEED)
    net = neat.nn.FeedForwardNetwork.create(individual, config)

    for _ in range(MAX_STEPS):
        env.render()
        action = net.activate(env_obs)
        env_obs, _, done, terminated, _ = env.step(np.argmax(action))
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
MAX_GEN = 100
MAX_STEPS = 200
ENVIROMENT = "MountainCar-v0"
CONFIG = "MountainCar-Config"

if __name__ == "__main__":
    # for _ in range(3):
    SEED = random.randint(10, 1000)
    random.seed(SEED)
    np.random.seed(SEED)
    winner, config, stats = NEAT()
    visualize(winner, config) # it doesnt work well with the for loop
    plot_fitness([gen.fitness for gen in stats.most_fit_genomes])
