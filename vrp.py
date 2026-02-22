import sys 
import math
import functools
import numpy as np
import matplotlib.pyplot as plt
from xml.etree import ElementTree
from collections import namedtuple
from matplotlib import collections as mc

Vertex = namedtuple('Vertex', ['id', 'x', 'y'])

@functools.lru_cache(maxsize=None) 
def euclidean_distance(v1, v2):
    return math.sqrt((v1.x - v2.x)**2 + (v1.y - v2.y)**2)

def parse_xml(filepath):
    root = ElementTree.parse(filepath).getroot()
    start_location = 0
    locations = []
    for location in root.findall('.//node'):
        id = int(location.attrib['id'])
        type = int(location.attrib['type'])
        if (type == 0):
            start_location = id - 1
        locations.append( Vertex(id, float(location.find('cx').text), 
                            float(location.find('cy').text)) )

    capacity = float(root.find('.//vehicle_profile/capacity').text)
  
    demands = [0] * len(locations) 
    for request in root.findall('.//request'):
        location_idx = int(request.attrib['node'])
        demands[location_idx-1] = float(request.find('quantity').text)

    return locations, demands, capacity, start_location


############################## ACO IMPLEMENTATION ############################## 


def generate_route(locations, demands, unvisited_set, pheromone_matrix, dist_matrix, alpha, 
                   beta, start_location, capacity, depot_bias=0.5):
    route = [locations[start_location]]
    load = 0
    current = start_location
    while True:
        feasible = [i for i in unvisited_set if demands[i] + load <= capacity]
        if not feasible:
            break
        probs = []
        for customer in feasible:
            pheremones = pheromone_matrix[current][customer] ** alpha
            heuristic = (1 / dist_matrix[current][customer]) ** beta
            desirability = (1 / (dist_matrix[current][customer] + dist_matrix[customer][start_location])) ** depot_bias  # return to depot awareness
            probs.append(pheremones * heuristic * desirability)

        probs = np.array(probs)

        next_node = np.random.choice(feasible, p=probs/probs.sum())

        route.append(locations[next_node])
        load += demands[next_node]
        unvisited_set.remove(next_node)
        current = next_node

    route.append(locations[start_location])
    return unvisited_set, route


def generate_routes(locations, demands, capacity, pheromone_matrix, dist_matrix, alpha, beta, start_location):
    unvisited_set = set(range(len(locations)))
    unvisited_set.remove(start_location)  
    vehicles_routes = []

    while unvisited_set:  
        unvisited_set, route = generate_route(locations, demands, unvisited_set, 
                pheromone_matrix, dist_matrix, alpha, beta, start_location, capacity)
        vehicles_routes.append(route)

    return vehicles_routes


def calculate_fitness(vehicle_routes, dist_matrix, route_penalty=0.0):
    total_cost = 0
    for route in vehicle_routes: # route == node 
        for i in range(len(route) - 1):
            total_cost += dist_matrix[route[i].id-1][route[i + 1].id-1] 
    total_cost += route_penalty * len(vehicle_routes)
    return total_cost

def update_pheromone_matrix(P, top_solutions, Q=100, rho=0.6):
    delta_pheromone = np.zeros_like(P)
    for sol, cost in top_solutions:
        for route in sol:
            for i in range(len(route) - 1):
                delta_pheromone[route[i].id-1][route[i + 1].id-1] += Q / cost
    return (1 - rho) * P + delta_pheromone

def initialize_pheromone_matrix(locations, demands, capacity, dist_matrix, initial_pheromone=0.01, scale=0.6):
    pheromone_matrix = np.full((len(locations), len(locations)), initial_pheromone)
    for i in range(len(locations)):
        for j in range(len(locations)):
            if i != j:
                distance = dist_matrix[i][j]
                capacity_compability = capacity / (demands[i] + demands[j]) # higher if the demands together are smaller 
                desirability = (1 / distance) * (scale * capacity_compability)
                pheromone_matrix[i][j] += desirability
    return pheromone_matrix

def get_distance_matrix(size, locations):
    dist_matrix = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            dist_matrix[i][j] = euclidean_distance(locations[i], locations[j])
    return dist_matrix

def aco_vrp(locations, costumer_demands, capacity, start_location, 
                   elite_number, vehicle_number=400, max_iter=20, alpha=0.8, 
                   beta=2.5, rho=0.6, route_penalty=1.5):
    
    dist_matrix = get_distance_matrix(len(locations), locations)
    pheromone_matrix = initialize_pheromone_matrix(locations, costumer_demands, capacity, dist_matrix)
    best_solution = None
    best_minimum_distance = float('inf')
    log = []

    for _ in range(max_iter):
        solutions = [   generate_routes(locations, costumer_demands, capacity, 
                        pheromone_matrix, dist_matrix, alpha, beta, start_location)
                        for _ in range(vehicle_number)]
        costs = [ calculate_fitness(sol, dist_matrix, route_penalty) for sol in solutions ]

        solution_fitness_pairs = list(zip(solutions, costs))
        solution_fitness_pairs.sort(key=lambda x: x[1])
        elite = solution_fitness_pairs[:elite_number]

        pheromone_matrix = update_pheromone_matrix(pheromone_matrix, elite, Q=capacity, rho=rho)

        best_sol = elite[0][0]
        minimum_dist = elite[0][1] - route_penalty * len(best_sol)

        if minimum_dist < best_minimum_distance:
            best_minimum_distance = minimum_dist
            best_solution = best_sol
        log.append(best_minimum_distance)

    return best_solution, int(best_minimum_distance), pheromone_matrix, log

####################### INPUT - OUTPUT ####################################


filename = sys.argv[1]
locations, costumer_demands, capacity, start_location = parse_xml(filename)
solution, minimum_distance, pheromone_matrix, log = aco_vrp(locations, costumer_demands, capacity, start_location, int(sys.argv[2]))

print("\nBest Routes:")
for idx, route in enumerate(solution, 1):
    route_positions = [loc_pos.id for loc_pos in route]
    print(f"Route {idx}: {route_positions}")
print(f"Total distance: {minimum_distance:.2f}")


####################### CONVERGENCE GRAPHS ####################################

plt.plot(log)
step = max((int(max(log)) - minimum_distance) // 10, 1) 
plt.yticks(range(minimum_distance, int(max(log)) + 1, step))
plt.xticks(range(0, len(log), 4)) 
plt.title(f"{filename} -VRP using ACO - Fitness Convergence - Angie Granda")
plt.ylabel("Fitness")
plt.xlabel("Iterations")
plt.show()

####################### ROUTE GRAPHS ####################################

def plot_vrp_routes_with_pheromones(locations, routes, pheromone_matrix, start_location=0):

    lines_routes = []     
    lines_pheromone = [] 
    pheromones = []

    for route in routes:
        subroute = []
        for i in range(len(route) - 1):
            subroute.append([(route[i].x, route[i].y), (route[i + 1].x, route[i + 1].y)])
        lines_routes.append(subroute)

    for i in range(len(locations)):
        for j in range(len(locations)):
            if i != j and pheromone_matrix[i][j] > 0.01:
                lines_pheromone.append( [(locations[i].x, locations[i].y), 
                                        (locations[j].x, locations[j].y)])
                pheromones.append(pheromone_matrix[i][j])

    fig, ax = plt.subplots(figsize=(12, 8))

    colormap = plt.cm.viridis 
    norm = plt.Normalize(vmin=0, vmax=len(lines_routes)-1)

    for idx, route in enumerate(lines_routes):
        color = colormap(norm(idx))
        route_lines = mc.LineCollection(lines_routes[idx], colors=[color], linewidths=3.5, alpha=1)
        ax.add_collection(route_lines)

    for vertex_loc in locations:
        ax.scatter([vertex_loc.x], [vertex_loc.y], 
                   c='green' if vertex_loc.id == (start_location + 1) else 'black', 
                   s=130 if vertex_loc.id == (start_location + 1) else 60)
        ax.text(vertex_loc.x + 0.05, vertex_loc.y + 0.05, 
                'Depot' if vertex_loc.id == (start_location + 1) else f'{vertex_loc.id}', 
                fontsize=10, color='black')

    pheromone_lines = mc.LineCollection(lines_pheromone, colors='red', linewidths=np.clip(pheromones, 0.1, 1.5), alpha=0.6)
    ax.add_collection(pheromone_lines)

    customers = [n for i, n in enumerate(locations) if i != start_location]
    ax.scatter([v.x for v in customers], [v.y for v in customers], c='blue', s=30, label='Customers')

    ax.autoscale()
    ax.set_title(f"{filename} - VRP using ACO, # Vehicles = {len(solution)}, Total Distance = {minimum_distance} - Angie Granda")
    ax.legend()
    plt.grid(True)
    plt.show()

plot_vrp_routes_with_pheromones(locations, solution, pheromone_matrix, start_location)