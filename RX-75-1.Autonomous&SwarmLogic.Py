
"""
RX-75 GunTank Swarm Autonomy & Logic Simulation
Methodology alignment: Section 2.1.3 (Python-native stack)
"""

import math
import random
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
try:
    import pymunk
    import pymunk.pyplot_util
    PYMUNK_AVAILABLE = True
except ImportError:
    PYMUNK_AVAILABLE = False
import simpy
from typing import List, Tuple, Dict, Any

# ========================== 1. AGENT CLASS ==========================
class GunTankAgent:
    """Individual swarm unit with state and control interface."""
    def __init__(self, agent_id: int, start_pos: Tuple[float, float]):
        self.id = agent_id
        self.pos = np.array(start_pos, dtype=float)
        self.vel = np.array([0.0, 0.0])
        self.angle = 0.0
        self.active = True          # Alive/operational
        self.battery = 100.0        # %
        self.goal = np.array([10.0, 10.0])   # default goal

    def update_kinematics(self, dt: float, force: np.ndarray, max_speed: float = 2.0):
        """Apply control force to update velocity and position."""
        acc = force / 10.0   # mass = 10 kg
        self.vel += acc * dt
        speed = np.linalg.norm(self.vel)
        if speed > max_speed:
            self.vel = self.vel / speed * max_speed
        self.pos += self.vel * dt
        if self.pos[0] < 0: self.pos[0] = 0
        if self.pos[1] < 0: self.pos[1] = 0
        # also impose arena bounds (e.g., 20x20)
        self.pos = np.clip(self.pos, 0, 20)

    def to_pymunk_body(self, space, radius=0.2):
        """Create a pymunk body for collision detection."""
        mass = 10.0
        moment = pymunk.moment_for_circle(mass, 0, radius)
        body = pymunk.Body(mass, moment)
        body.position = self.pos
        shape = pymunk.Circle(body, radius)
        shape.elasticity = 0.5
        shape.friction = 0.7
        shape.collision_type = 1
        space.add(body, shape)
        return body


# ========================== 2. CONTROL ALGORITHMS ==========================
class PotentialFieldController:
    """
    Decentralized potential field: attract to goal, repel from obstacles & neighbors.
    """
    def __init__(self, agent: GunTankAgent, gain_attract=2.0, gain_repel=5.0, repel_radius=1.5):
        self.agent = agent
        self.g_att = gain_attract
        self.g_rep = gain_repel
        self.repel_r = repel_radius

    def compute_force(self, all_agents: List[GunTankAgent], obstacles: List[np.ndarray] = None):
        force = np.zeros(2)
        # Attraction to goal
        to_goal = self.agent.goal - self.agent.pos
        dist_goal = np.linalg.norm(to_goal)
        if dist_goal > 0.1:
            force += self.g_att * to_goal / dist_goal
        # Repulsion from other agents
        for other in all_agents:
            if other is self.agent or not other.active:
                continue
            delta = self.agent.pos - other.pos
            dist = np.linalg.norm(delta)
            if dist < self.repel_r and dist > 0:
                force += self.g_rep * (delta / dist) * (1 - dist/self.repel_r)**2
        # (Optional) Repulsion from static obstacles (walls, rocks)
        if obstacles:
            for obs in obstacles:
                delta = self.agent.pos - obs
                dist = np.linalg.norm(delta)
                if dist < self.repel_r:
                    force += self.g_rep * (delta / dist) * (1 - dist/self.repel_r)**2
        return force


class LeaderFollowerController:
    """
    Simple leader-follower: follower moves toward leader with separation.
    """
    def __init__(self, agent: GunTankAgent, leader_id: int, separation_dist=1.0, gain=1.5):
        self.agent = agent
        self.leader_id = leader_id
        self.sep_dist = separation_dist
        self.gain = gain

    def compute_force(self, all_agents: List[GunTankAgent]):
        leader = next((a for a in all_agents if a.id == self.leader_id and a.active), None)
        if leader is None:
            return np.zeros(2)
        delta = leader.pos - self.agent.pos
        dist = np.linalg.norm(delta)
        if dist > self.sep_dist:
            desired = self.gain * delta
        else:
            desired = np.zeros(2)  # hold position
        # separation from others (avoid crowding)
        sep = np.zeros(2)
        for other in all_agents:
            if other is self.agent or other is leader or not other.active:
                continue
            diff = self.agent.pos - other.pos
            d = np.linalg.norm(diff)
            if d < 0.8:
                sep += diff / (d + 0.1)
        return desired + 0.5 * sep


# ========================== 3. SIMULATION WORLD ==========================
class SwarmSimulator:
    """
    Manages agents, physics (Pymunk optional), control loops, and data collection.
    """
    def __init__(self, width=20, height=20, use_physics=True):
        self.width = width
        self.height = height
        self.use_physics = use_physics and PYMUNK_AVAILABLE
        self.agents: List[GunTankAgent] = []
        self.controllers: List = []
        self.space = None
        self.bodies = []
        if self.use_physics:
            self.space = pymunk.Space()
            self.space.gravity = (0, 0)
            # add walls
            walls = [
                pymunk.Segment(self.space.static_body, (0,0), (width,0), 1),
                pymunk.Segment(self.space.static_body, (width,0), (width,height), 1),
                pymunk.Segment(self.space.static_body, (width,height), (0,height), 1),
                pymunk.Segment(self.space.static_body, (0,height), (0,0), 1)
            ]
            for w in walls:
                w.elasticity = 0.8
                w.friction = 0.5
                self.space.add(w)

    def add_agent(self, agent: GunTankAgent, controller):
        self.agents.append(agent)
        self.controllers.append(controller)
        if self.use_physics:
            body = agent.to_pymunk_body(self.space)
            self.bodies.append(body)

    def step(self, dt=0.05):
        # compute forces from controllers
        forces = []
        for ctrl in self.controllers:
            if isinstance(ctrl, PotentialFieldController):
                f = ctrl.compute_force(self.agents, obstacles=None)
            elif isinstance(ctrl, LeaderFollowerController):
                f = ctrl.compute_force(self.agents)
            else:
                f = np.zeros(2)
            forces.append(f)
        # update kinematics
        for agent, force in zip(self.agents, forces):
            if agent.active:
                agent.update_kinematics(dt, force)
                if self.use_physics:
                    # sync pymunk body position to agent state
                    body = self.bodies[self.agents.index(agent)]
                    body.position = agent.pos
        if self.use_physics:
            self.space.step(dt)

    def get_positions(self):
        return [ag.pos.copy() for ag in self.agents]

    def is_mission_accomplished(self, tolerance=1.0):
        """Check if at least one agent reached its goal."""
        for ag in self.agents:
            if ag.active and np.linalg.norm(ag.pos - ag.goal) < tolerance:
                return True
        return False


# ========================== 4. VISUALIZATION ==========================
def run_visual_demo():
    """Example: 5 agents, 1 leader, 4 followers, run simulation with animation."""
    sim = SwarmSimulator(width=20, height=20, use_physics=False)
    # create leader
    leader = GunTankAgent(0, (2, 2))
    leader.goal = (15, 15)
    leader_controller = PotentialFieldController(leader, gain_attract=2.0)
    sim.add_agent(leader, leader_controller)
    # create followers
    for i in range(1, 5):
        follower = GunTankAgent(i, (2 + i*0.5, 2 + i*0.3))
        follower.goal = leader.goal
        fc = LeaderFollowerController(follower, leader_id=0, separation_dist=1.2)
        sim.add_agent(follower, fc)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_title("GunTank Swarm - Leader-Follower + Potential Fields")
    scat = ax.scatter([], [], c='blue', s=50)
    leader_scat = ax.scatter([], [], c='red', s=80)

    def animate(frame):
        for _ in range(2):   # multiple substeps for smoothness
            sim.step(dt=0.05)
        poses = sim.get_positions()
        if poses:
            xs = [p[0] for i,p in enumerate(poses)]
            ys = [p[1] for i,p in enumerate(poses)]
            scat.set_offsets(np.c_[xs, ys])
            # highlight leader (id=0)
            leader_pos = poses[0] if len(poses) > 0 else [0,0]
            leader_scat.set_offsets([leader_pos])
        return scat, leader_scat

    ani = animation.FuncAnimation(fig, animate, interval=50, blit=False)
    plt.show()


# ========================== 5. MONTE CARLO MISSION SUCCESS ==========================
def monte_carlo_mission_success(swarm_sizes=[5,10,20,50],
                                 p_kill_single=0.10,
                                 p_kill_swarm=0.40,
                                 n_iter=10000):
    """
    Compute probability that at least one unit survives.
    Returns: dict {N: success_probability}
    """
    results = {}
    for N in swarm_sizes:
        successes = 0
        for _ in range(n_iter):
            # number of destroyed units
            destroyed = np.random.binomial(N, p_kill_swarm)
            if destroyed < N:  # at least one alive
                successes += 1
        prob = successes / n_iter
        results[N] = prob
        print(f"Swarm size {N:2d} | p_kill={p_kill_swarm} | Mission success = {prob:.4f}")
    # single unit benchmark
    single_success = 1 - p_kill_single
    print(f"\nSingle high-end unit (p_kill={p_kill_single}): success = {single_success:.4f}")
    return results

# ========================== 6. COMMUNICATION RELIABILITY (SimPy) ==========================
class CommsSimulation:
    """
    Discrete-event model of packet loss and latency.
    """
    def __init__(self, num_agents=10, loss_rate=0.2, avg_latency=0.1):
        self.env = simpy.Environment()
        self.num_agents = num_agents
        self.loss_rate = loss_rate
        self.avg_latency = avg_latency
        self.packets_sent = 0
        self.packets_received = 0

    def send_packet(self, from_id, to_id):
        self.packets_sent += 1
        # random loss
        if random.random() < self.loss_rate:
            return
        # delivery delay
        delay = random.expovariate(1.0 / self.avg_latency)
        yield self.env.timeout(delay)
        self.packets_received += 1

    def run(self, duration=100):
        def periodic_send():
            while True:
                for i in range(self.num_agents):
                    for j in range(self.num_agents):
                        if i != j:
                            self.env.process(self.send_packet(i, j))
                yield self.env.timeout(1.0)  # send every second
        self.env.process(periodic_send())
        self.env.run(until=duration)
        delivery_ratio = self.packets_received / self.packets_sent if self.packets_sent else 0
        return delivery_ratio


# ========================== 7. MAIN (RUN ALL DEMOS) ==========================
if __name__ == "__main__":
    print("=== RX-75 GunTank Swarm Autonomy Simulation ===\n")

    # 1. Visual simulation (will open a window)
    print("Starting visual swarm simulation... (close window to continue)")
    run_visual_demo()

    # 2. Monte Carlo mission success analysis
    print("\n--- Monte Carlo Mission Success ---")
    monte_carlo_mission_success(swarm_sizes=[5,10,20,50], p_kill_swarm=0.4)

    # 3. Communication reliability simulation (optional)
    print("\n--- Communication Reliability (SimPy) ---")
    comm_sim = CommsSimulation(num_agents=10, loss_rate=0.3, avg_latency=0.05)
    deliv_ratio = comm_sim.run(duration=50)
    print(f"Packet delivery ratio under 30% loss: {deliv_ratio:.2f}")

    print("\nAll simulations completed. Extend with PSO / MARL as needed.")