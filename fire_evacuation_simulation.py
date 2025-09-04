from mesa import Agent, Model
from mesa.space import MultiGrid
from mesa.time import SimultaneousActivation
import random
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import animation
import numpy as np

# === AGENTS ===

class PersonAgent(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)
        self.panic = random.uniform(0.1, 1.0)
        self.exited = False

    def step(self):
        if self.exited:
            return

        cellmates = self.model.grid.get_cell_list_contents([self.pos])
        if any(isinstance(obj, FireAgent) for obj in cellmates):
            self.panic = min(1.0, self.panic + 0.2)

        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        neighbors = [pos for pos in neighbors if self.model.passable(pos)]
        exits = [pos for pos in neighbors if any(isinstance(obj, ExitAgent) for obj in self.model.grid.get_cell_list_contents(pos))]

        if exits:
            self.model.grid.move_agent(self, exits[0])
            if any(isinstance(obj, ExitAgent) for obj in self.model.grid.get_cell_list_contents(self.pos)):
                self.exited = True
                self.model.survivors += 1
        else:
            if self.model.strategy == "panic_random":
                random.shuffle(neighbors)
            elif self.model.strategy == "shortest_exit":
                nearest_exit = min(self.model.exit_locations,
                                   key=lambda pos: (pos[0]-self.pos[0])**2 + (pos[1]-self.pos[1])**2)
                neighbors.sort(key=lambda pos: (pos[0]-nearest_exit[0])**2 + (pos[1]-nearest_exit[1])**2)

            for pos in neighbors:
                if self.model.grid.is_cell_empty(pos):
                    self.model.grid.move_agent(self, pos)
                    break

class FireAgent(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)

    def step(self):
        neighbors = self.model.grid.get_neighborhood(self.pos, moore=True, include_center=False)
        for pos in neighbors:
            if random.random() < self.model.fire_spread_chance:
                if all(not isinstance(obj, FireAgent) for obj in self.model.grid.get_cell_list_contents(pos)) and self.model.passable(pos):
                    self.model.new_fires.append(pos)

class ExitAgent(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)

class ObstacleAgent(Agent):
    def __init__(self, unique_id, model):
        super().__init__(unique_id, model)

# === MODEL ===

class EvacuationModel(Model):
    def __init__(self, width=15, height=15, num_people=20, fire_spread_chance=0.15, strategy="shortest_exit", exit_strategy="corners"):
        super().__init__()
        self.grid = MultiGrid(width, height, True)
        self.schedule = SimultaneousActivation(self)
        self.fire_spread_chance = fire_spread_chance
        self.new_fires = []
        self.survivors = 0
        self.num_people = num_people
        self.strategy = strategy

        if exit_strategy == "corners":
            self.exit_locations = [(0, 0), (width - 1, height - 1)]
        elif exit_strategy == "edges":
            self.exit_locations = [(0, height // 2), (width - 1, height // 2)]
        elif exit_strategy == "central":
            self.exit_locations = [(width // 2, 0), (width // 2, height - 1)]

        for pos in self.exit_locations:
            exit = ExitAgent(self.next_id(), self)
            self.grid.place_agent(exit, pos)
            self.schedule.add(exit)

        for _ in range(int(width * height * 0.1)):
            x, y = self.random.randrange(width), self.random.randrange(height)
            if self.grid.is_cell_empty((x, y)) and (x, y) not in self.exit_locations:
                obs = ObstacleAgent(self.next_id(), self)
                self.grid.place_agent(obs, (x, y))

        for _ in range(num_people):
            person = PersonAgent(self.next_id(), self)
            x, y = self.random.randrange(width), self.random.randrange(height)
            while not self.grid.is_cell_empty((x, y)):
                x, y = self.random.randrange(width), self.random.randrange(height)
            self.grid.place_agent(person, (x, y))
            self.schedule.add(person)

        fire = FireAgent(self.next_id(), self)
        self.grid.place_agent(fire, (width // 2, height // 2))
        self.schedule.add(fire)

    def passable(self, pos):
        return all(not isinstance(a, ObstacleAgent) for a in self.grid.get_cell_list_contents(pos))

    def step(self):
        self.new_fires = []
        self.schedule.step()

        for pos in self.new_fires:
            new_fire = FireAgent(self.next_id(), self)
            self.grid.place_agent(new_fire, pos)
            self.schedule.add(new_fire)

    def evaluate_exits(self):
        total_distance = 0
        for agent in self.schedule.agents:
            if isinstance(agent, PersonAgent) and not agent.exited:
                nearest_exit = min(self.exit_locations,
                                   key=lambda pos: (pos[0] - agent.pos[0])**2 + (pos[1] - agent.pos[1])**2)
                total_distance += ((agent.pos[0] - nearest_exit[0])**2 + (agent.pos[1] - nearest_exit[1])**2) * 0.5
        return total_distance

    def optimize_exits(self, n_trials=10):
        best_score = float('inf')
        best_locations = []

        for _ in range(n_trials):
            exits = [(random.randint(0, self.grid.width - 1), random.randint(0, self.grid.height - 1)) for _ in range(2)]
            self.exit_locations = exits
            self.reset_simulation()
            self.run()
            score = self.evaluate_exits()

            if score < best_score:
                best_score = score
                best_locations = exits

        return best_locations

    def reset_simulation(self):
        pass  # Placeholder

    def run(self):
        for _ in range(100):
            self.step()
            if all(a.exited for a in self.schedule.agents if isinstance(a, PersonAgent)):
                break

# === VISUALIZER ===

class Visualizer:
    def __init__(self, model):
        self.model = model
        self.grid = model.grid
        self.width = model.grid.width
        self.height = model.grid.height
        self.frames = []

    def capture_frame(self):
        grid_data = [[0 for _ in range(self.width)] for _ in range(self.height)]
        for x in range(self.width):
            for y in range(self.height):
                contents = self.grid.get_cell_list_contents((x, y))
                for obj in contents:
                    if isinstance(obj, ExitAgent):
                        grid_data[y][x] = 3
                    elif isinstance(obj, FireAgent):
                        grid_data[y][x] = 2
                    elif isinstance(obj, PersonAgent):
                        grid_data[y][x] = 1
                    elif isinstance(obj, ObstacleAgent):
                        grid_data[y][x] = 4
        self.frames.append(grid_data)

    def show_animation(self):
        cmap = mcolors.ListedColormap(['white', 'blue', 'red', 'green', 'black'])
        bounds = [0, 1, 2, 3, 4, 5]
        norm = mcolors.BoundaryNorm(bounds, cmap.N)

        fig, ax = plt.subplots()

        def update(frame):
            ax.clear()
            ax.imshow(frame, cmap=cmap, norm=norm)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title("Evacuation Simulation")

        ani = animation.FuncAnimation(fig, update, frames=self.frames, repeat=False, interval=300)
        plt.show()

    def show_optimization(self, best_locations):
        plt.scatter([x for x, y in best_locations], [y for x, y in best_locations],
                    c='green', s=200, marker='s', label='Optimized Exits')
        plt.legend()

# === RUN MULTIPLE SCENARIOS ===

def run_experiment(strategy):
    model = EvacuationModel(strategy=strategy)
    viz = Visualizer(model)
    steps = 0

    for _ in range(100):
        viz.capture_frame()
        model.step()
        steps += 1
        if all(a.exited for a in model.schedule.agents if isinstance(a, PersonAgent)):
            break

    viz.capture_frame()
    viz.show_animation()

    print(f"\nStrategy: {strategy}")
    print(f"  ✅ Survivors: {model.survivors}/{model.num_people}")
    print(f"  ⏱️ Evacuation Time: {steps} steps")
    print(f"  🔥 Fire Size: {sum(1 for a in model.schedule.agents if isinstance(a, FireAgent))} cells")

run_experiment("shortest_exit")
run_experiment("panic_random")
