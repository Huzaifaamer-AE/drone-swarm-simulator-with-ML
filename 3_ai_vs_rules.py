"""
3_ai_vs_rules.py  -  THE NEURAL NETWORK FLIES. RULES vs AI, SIDE BY SIDE
=========================================================================
Run:   python3 3_ai_vs_rules.py          (needs 2_train_brain.py to have run first)

What you will see
-----------------
LEFT   : the swarm flown by the hand-written rules (the teacher)
MIDDLE : the SAME world, same start, flown by the neural network (the student)
         The network never saw the rules' equations, only examples.
RIGHT  : the neural network "thinking", live, for ONE drone (circled in white).
         Each dot is a neuron, its colour shows how strongly it fires:
           input layer (44)  ->  hidden layer 1 (64)  ->  hidden layer 2 (64)  ->  output (2)
         Lines show the strongest connections (weights): red = positive, blue = negative.
         Below it: what the network says (ax, ay) vs what the teacher would say.

Before the animation, the console prints a comparison table over several
random worlds: waypoints reached, collisions, obstacle hits.

HOW THE NETWORK COMPUTES (the "forward pass")
---------------------------------------------
This script does the network's maths BY HAND with NumPy (see forward_pass),
so you can see there is no magic. For one drone:
    x  = its 44 numbers, rescaled by the StandardScaler
    h1 = relu(x  @ W1 + b1)      64 numbers   (@ = matrix multiplication)
    h2 = relu(h1 @ W2 + b2)      64 numbers
    a  =      h2 @ W3 + b3        2 numbers   = the acceleration (ax, ay)
relu(z) = max(0, z): a neuron is either silent (0) or fires in proportion to
its input. W and b are the ~7,000 numbers that training adjusted.
We check that our hand-made result equals sklearn's model.predict.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import joblib

import swarm_core as sc

SEED = 2024            # the world used for the animation (try others!)
WATCHED_DRONE = 0      # whose "brain" is shown on the right
COMPARE_SEEDS = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
COMPARE_STEPS = 500    # 50 s per world
EDGES_PER_LAYER = 120  # how many of the strongest connections to draw
SAFETY_SHIELD = False  # True -> rules take over a drone only in danger (see swarm_core.shielded_accelerations)
SAVE_GIF = False
GIF_FRAMES = 300

MODEL_PATH = "models/swarm_brain.joblib"
if not os.path.exists(MODEL_PATH):
    print("No trained model found. Run this first:  python3 2_train_brain.py")
    raise SystemExit

model = joblib.load(MODEL_PATH)
scaler = model.named_steps["scaler"]
mlp = model.named_steps["mlp"]
layer_sizes = [sc.N_FEATURES]
for b in mlp.intercepts_:
    layer_sizes.append(len(b))          # e.g. [44, 64, 64, 2]


# =============================================================================
# The network's maths, by hand
# =============================================================================

def forward_pass(features):
    """
    Returns a list with the values of every layer: [inputs, hidden1, hidden2, outputs].
    mlp.coefs_[k] is the weight matrix from layer k to layer k+1,
    mlp.intercepts_[k] the biases of layer k+1.
    """
    x = (features - scaler.mean_) / scaler.scale_     # what StandardScaler does
    layers = [x]
    for k in range(len(mlp.coefs_)):
        z = layers[-1] @ mlp.coefs_[k] + mlp.intercepts_[k]
        is_last_layer = (k == len(mlp.coefs_) - 1)
        if is_last_layer:
            layers.append(z)                 # output layer: no relu (it's a regressor)
        else:
            layers.append(np.maximum(0, z))  # relu
    return layers


# =============================================================================
# Part 1: numbers first. Fly several worlds with both pilots, no graphics.
# =============================================================================

def fly(pilot, seed, n_steps):
    rng = np.random.default_rng(seed)
    waypoints, obstacles = sc.make_world(rng)
    positions, velocities = sc.make_swarm(rng, waypoints[0])
    k = 1
    totals = {"waypoints": 0, "collisions": 0, "obstacle_hits": 0, "min_distance": 1e9,
              "longest_lost": 0.0, "takeovers": 0}
    lost_streak = [0] * sc.N_DRONES
    for step in range(n_steps):
        if pilot == "rules":
            acc = sc.all_rule_accelerations(positions, velocities, waypoints[k], obstacles)
        elif pilot == "shielded":
            acc, takeovers = sc.shielded_accelerations(model, positions, velocities,
                                                       waypoints[k], obstacles)
            totals["takeovers"] += takeovers
        else:
            acc = sc.network_accelerations(model, positions, velocities, waypoints[k], obstacles)
        positions, velocities = sc.move_drones(positions, velocities, acc)
        k, reached = sc.update_waypoint(k, positions, waypoints)
        if reached:
            totals["waypoints"] += 1
        m = sc.swarm_metrics(positions, velocities, obstacles)
        totals["collisions"] += m["collisions"]
        totals["obstacle_hits"] += m["obstacle_hits"]
        totals["min_distance"] = min(totals["min_distance"], m["min_distance"])
        # a drone is "lost" while it is more than 25 m from the swarm's median position
        middle = np.median(np.array(positions), axis=0)
        for i in range(sc.N_DRONES):
            if sc.length(positions[i] - middle) > 25:
                lost_streak[i] += 1
            else:
                lost_streak[i] = 0
            totals["longest_lost"] = max(totals["longest_lost"], lost_streak[i] * sc.DT)
    return totals


print("Comparing pilots on %d random worlds (%d s each)..." % (len(COMPARE_SEEDS), COMPARE_STEPS * sc.DT))
print("%-6s %-8s %10s %16s %19s %13s %13s" % ("world", "pilot", "waypoints", "collision-steps",
                                               "obstacle-hit-steps", "closest (m)", "lost (s)"))
PILOTS = ["rules", "network", "shielded"]   # shielded = network + safety shield
grand = {}
for pilot in PILOTS:
    grand[pilot] = [0, 0, 0, 0]
for seed in COMPARE_SEEDS:
    for pilot in PILOTS:
        r = fly(pilot, seed, COMPARE_STEPS)
        grand[pilot][0] += r["waypoints"]
        grand[pilot][1] += r["collisions"]
        grand[pilot][2] += r["obstacle_hits"]
        grand[pilot][3] += r["takeovers"]
        print("%-6d %-8s %10d %16d %19d %13.2f %13.0f" % (seed, pilot, r["waypoints"], r["collisions"],
                                                          r["obstacle_hits"], r["min_distance"],
                                                          r["longest_lost"]))
for pilot in PILOTS:
    print("TOTAL  %-8s %10d %16d %19d" % (pilot, grand[pilot][0], grand[pilot][1], grand[pilot][2]))
drone_steps = len(COMPARE_SEEDS) * COMPARE_STEPS * sc.N_DRONES
print("Shield took over %.1f%% of the time (the network flew the other %.1f%%)"
      % (100.0 * grand["shielded"][3] / drone_steps, 100 - 100.0 * grand["shielded"][3] / drone_steps))
print("(collision-steps: drone pairs closer than %.0f m, counted every 0.1 s)\n" % sc.COLLISION_DISTANCE)

# sanity check: our hand-written forward pass must equal sklearn's predict
check = np.random.default_rng(0).normal(size=sc.N_FEATURES)
assert np.allclose(forward_pass(check)[-1], model.predict(check.reshape(1, -1))[0]), \
    "forward pass mismatch"
print("Hand-made forward pass matches model.predict. Starting animation...")


# =============================================================================
# Part 2: the animation. Two swarms in the same world, same start.
# =============================================================================
rng = np.random.default_rng(SEED)
waypoints, obstacles = sc.make_world(rng)
start_p, start_v = sc.make_swarm(rng, waypoints[0])

swarms = {}
for name in ["rules", "network"]:
    swarms[name] = {
        "positions": [p.copy() for p in start_p],
        "velocities": [v.copy() for v in start_v],
        "waypoint_index": 1, "collisions": 0, "hits": 0, "takeovers": 0,
    }
step_counter = {"step": 0}

fig = plt.figure(figsize=(17, 6.5))
ax_rules = fig.add_subplot(1, 3, 1)
ax_net = fig.add_subplot(1, 3, 2)
ax_brain = fig.add_subplot(1, 3, 3)

drawn = {}
for name, ax, colour in [("rules", ax_rules, "#4fc3f7"), ("network", ax_net, "#ff9f43")]:
    ax.set_xlim(0, sc.WORLD_SIZE)
    ax.set_ylim(0, sc.WORLD_SIZE)
    ax.set_aspect("equal")
    ax.set_facecolor("#0b1622")
    ax.set_xticks([])
    ax.set_yticks([])
    for obstacle in obstacles:
        ax.add_patch(plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color="#5b6b7a"))
    s = swarms[name]
    arrows = ax.quiver([p[0] for p in s["positions"]], [p[1] for p in s["positions"]],
                       np.ones(sc.N_DRONES), np.zeros(sc.N_DRONES), color=colour,
                       scale=35, width=0.007, headwidth=4, headlength=5, pivot="middle")
    goal_marker, = ax.plot([], [], marker="*", color="#f2c14e", markersize=18)
    title = ax.set_title("")
    drawn[name] = {"arrows": arrows, "goal": goal_marker, "title": title}

watch_ring, = ax_net.plot([], [], marker="o", markersize=16, markerfacecolor="none",
                          markeredgecolor="white", markeredgewidth=1.5)

# ---- the brain panel: neuron positions ----
ax_brain.set_facecolor("#0b1622")
ax_brain.set_xlim(-0.3, len(layer_sizes) - 0.7)
ax_brain.set_ylim(-0.08, 1.05)
ax_brain.set_xticks(range(len(layer_sizes)))
ax_brain.set_xticklabels(["input\n(%d)" % layer_sizes[0], "hidden 1\n(%d)" % layer_sizes[1],
                          "hidden 2\n(%d)" % layer_sizes[2], "output\n(ax, ay)"])
ax_brain.set_yticks([])

node_x = []
node_y = []
layer_start = []          # index of the first node of each layer in node_x
for L in range(len(layer_sizes)):
    layer_start.append(len(node_x))
    n = layer_sizes[L]
    for k in range(n):
        node_x.append(L)
        if n <= 2:
            y = 0.65 - 0.3 * k                    # the 2 outputs: ax on top, ay below
        else:
            y = 0.05 + 0.9 * (1 - k / (n - 1))    # spread the layer from top to bottom
        node_y.append(y)

# draw only the strongest connections, otherwise it's ~7,000 lines of spaghetti
segments = []
colours = []
for L in range(len(mlp.coefs_)):
    W = mlp.coefs_[L]
    flat = np.abs(W).ravel()
    keep = np.argsort(flat)[-EDGES_PER_LAYER:]       # indices of the largest |w|
    biggest = flat[keep].max()
    for index in keep:
        a = index // W.shape[1]       # from-neuron
        b = index % W.shape[1]        # to-neuron
        start = layer_start[L] + a
        end = layer_start[L + 1] + b
        segments.append([(node_x[start], node_y[start]), (node_x[end], node_y[end])])
        strength = abs(W[a, b]) / biggest
        if W[a, b] > 0:
            colours.append((1.0, 0.35, 0.3, 0.6 * strength))
        else:
            colours.append((0.3, 0.55, 1.0, 0.6 * strength))
ax_brain.add_collection(LineCollection(segments, colors=colours, linewidths=0.7))
neurons = ax_brain.scatter(node_x, node_y, c=np.zeros(len(node_x)), cmap="inferno",
                           vmin=0, vmax=1, s=22, edgecolors="#333", linewidths=0.4, zorder=3)
brain_text = ax_brain.set_title("", fontsize=9, family="monospace")


def advance(name, pilot):
    s = swarms[name]
    goal = waypoints[s["waypoint_index"]]
    if pilot == "rules":
        acc = sc.all_rule_accelerations(s["positions"], s["velocities"], goal, obstacles)
    elif SAFETY_SHIELD:
        acc, takeovers = sc.shielded_accelerations(model, s["positions"], s["velocities"],
                                                   goal, obstacles)
        s["takeovers"] += takeovers
    else:
        acc = sc.network_accelerations(model, s["positions"], s["velocities"], goal, obstacles)
    s["positions"], s["velocities"] = sc.move_drones(s["positions"], s["velocities"], acc)
    s["waypoint_index"], reached = sc.update_waypoint(s["waypoint_index"], s["positions"], waypoints)
    m = sc.swarm_metrics(s["positions"], s["velocities"], obstacles)
    s["collisions"] += m["collisions"]
    s["hits"] += m["obstacle_hits"]


def update(frame):
    advance("rules", "rules")
    advance("network", "network")
    step_counter["step"] += 1
    t = step_counter["step"] * sc.DT

    net_label = "NETWORK + SHIELD" if SAFETY_SHIELD else "NEURAL NETWORK (student)"
    for name, label in [("rules", "RULES (teacher)"), ("network", net_label)]:
        s = swarms[name]
        d = drawn[name]
        d["arrows"].set_offsets(np.array(s["positions"]))
        headings = np.array([sc.unit(v) for v in s["velocities"]])
        d["arrows"].set_UVC(headings[:, 0], headings[:, 1])
        goal = waypoints[s["waypoint_index"]]
        d["goal"].set_data([goal[0]], [goal[1]])
        d["title"].set_text("%s   t=%.0f s\ncollision-steps %d | obstacle hits %d"
                            % (label, t, s["collisions"], s["hits"]))

    # brain of the watched drone (in the network swarm)
    s = swarms["network"]
    p = s["positions"][WATCHED_DRONE]
    watch_ring.set_data([p[0]], [p[1]])
    goal = waypoints[s["waypoint_index"]]
    neighbours = sc.get_neighbours(WATCHED_DRONE, s["positions"])
    features = sc.extract_features(WATCHED_DRONE, s["positions"], s["velocities"],
                                   goal, obstacles, neighbours)
    layers = forward_pass(features)
    teacher = sc.rule_acceleration(WATCHED_DRONE, s["positions"], s["velocities"],
                                   goal, obstacles, neighbours)

    # colour = activation, rescaled to 0..1 per layer so every layer is visible
    values = []
    for L in range(len(layers)):
        layer = np.abs(layers[L])
        top = layer.max()
        if top < 1e-9:
            top = 1.0
        values += list(layer / top)
    neurons.set_array(np.array(values))

    active1 = int(np.sum(layers[1] > 0))
    active2 = int(np.sum(layers[2] > 0))
    out = layers[-1]
    brain_text.set_text("Inside the neural network (drone %d)\n"
                        "network says : ax=%+.2f  ay=%+.2f m/s^2\n"
                        "teacher says : ax=%+.2f  ay=%+.2f m/s^2\n"
                        "neurons firing: hidden1 %d/%d, hidden2 %d/%d"
                        % (WATCHED_DRONE, out[0], out[1], teacher[0], teacher[1],
                           active1, layer_sizes[1], active2, layer_sizes[2]))
    return []


fig.subplots_adjust(left=0.02, right=0.99, bottom=0.08, top=0.84, wspace=0.08)
if SAVE_GIF:
    os.makedirs("figures", exist_ok=True)
    anim = FuncAnimation(fig, update, frames=GIF_FRAMES, interval=50)
    anim.save("figures/ai_vs_rules.gif", writer=PillowWriter(fps=20))
    print("Saved figures/ai_vs_rules.gif")
else:
    anim = FuncAnimation(fig, update, interval=30, cache_frame_data=False)   # keep 'anim'!
    plt.show()
