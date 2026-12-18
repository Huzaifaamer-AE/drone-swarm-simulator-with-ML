"""
2_train_brain.py  -  TEACH A NEURAL NETWORK TO FLY LIKE THE RULES
==================================================================
Run:   python3 2_train_brain.py            (takes a few minutes)
Quick: set QUICK_MODE = True below to test with 1/5 of the data (~1 minute)

This is "IMITATION LEARNING" (also called "behaviour cloning"):
a student (the neural network) learns by watching a teacher (the rules).

THE FOUR STAGES
---------------
1. RECORD THE TEACHER
   We fly the rule-based swarm in many random worlds. For every drone at every
   time step we write down one row of a giant table:
       X = what the drone saw   (44 numbers, see swarm_core.extract_features)
       y = what the rules did   (2 numbers: the acceleration ax, ay)

   Trick: "NOISE INJECTION". While recording, the drones are pushed slightly
   off course with random noise, but the label y is always the teacher's
   CORRECT answer. So the network also sees "slightly wrong" situations and
   learns how to recover from them, not only how to fly perfectly.

2. TRAIN THE STUDENT  (sklearn MLPRegressor)
   An MLP ("multi-layer perceptron") is a stack of layers of artificial
   neurons:   44 inputs -> 64 neurons -> 64 neurons -> 2 outputs
   Each neuron computes  relu(w1*x1 + w2*x2 + ... + b)   where
   relu(z) = max(0, z). Training = adjusting all the w's and b's
   (about 7,000 numbers here) so the outputs match the teacher's y.
   It does this by "gradient descent": measure the error, work out which
   direction to nudge each weight to reduce it, nudge, repeat thousands of times.

3. TEST HONESTLY
   We split the data BY EPISODE (whole flights), not by random rows. Step 101
   and step 102 of one flight are almost identical, so a random row split would
   put near-copies of the test data in the training data and the score would
   look falsely amazing. Scores:
       R^2 (R-squared): 1.0 = perfect, 0.0 = no better than always guessing
       the average. MAE = average size of the error in m/s^2.

4. DAgger  ("Dataset Aggregation", Ross et al. 2011 - real robotics research)
   A student that only watched a perfect teacher panics the first time it
   makes a mistake: small errors take it into situations it never saw, so it
   makes bigger errors ("compounding error"). DAgger fixes this:
       a) let the STUDENT fly,
       b) at every step ask the teacher "what would YOU have done here?",
       c) add those answers to the data, retrain, repeat.
   After each round we test the student in real closed-loop flight.

5. KEEP THE BEST PILOT, NOT THE BEST SCORE
   Every version (before DAgger, and after each round) is flight-tested on 8
   separate worlds. The one that FLIES best is saved. In an earlier run, the
   version with the highest R^2 actually hit obstacles the most: a good
   offline score does not guarantee good flying.

Output files:
   data/swarm_dataset.npz       the recorded table (X, y, episode ids)
   models/swarm_brain.joblib    the trained network (used by scripts 3 and 4)
   figures/training_*.png       learning curve and predicted-vs-true plots
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error

import swarm_core as sc

# ----------------------------- SETTINGS --------------------------------------
QUICK_MODE = False
N_EPISODES = 60            # teacher flights to record (more worlds = better generalisation)
STEPS_PER_EPISODE = 300    # 300 steps x 0.1 s = 30 s of flight each
NOISE_STD = 0.8            # m/s^2 of random "wind" added while recording
DAGGER_ROUNDS = 3
DAGGER_EPISODES = 15       # student flights per DAgger round
HIDDEN_LAYERS = (64, 64)   # two hidden layers of 64 neurons each
TEST_FRACTION = 0.2        # 20% of the episodes are kept for testing only
WILD_START_FRACTION = 0.3  # 30% of flights start somewhere random, drones scattered wide
VALIDATION_SEEDS = [3000, 3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010, 3011]   # flight-test worlds
HARD_ROW_REPEATS = 3       # near-obstacle rows are shown to the network this many times
SEED = 42

if QUICK_MODE:
    N_EPISODES = 8
    DAGGER_ROUNDS = 1
    DAGGER_EPISODES = 3

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("figures", exist_ok=True)


# =============================================================================
# STAGE 1 (and DAgger): fly one episode and record (X, y) rows
# =============================================================================

def record_episode(rng, model=None, noise_std=0.0, n_steps=STEPS_PER_EPISODE):
    """
    Flies one episode in a fresh random world and returns (X_rows, y_rows).

    model = None  -> the TEACHER flies (plus optional noise)     [stage 1]
    model given   -> the STUDENT flies, the teacher only labels  [DAgger]

    In both cases the label y is ALWAYS the teacher's answer for the state the
    drone is actually in. That is the whole trick behind DAgger.
    """
    waypoints, obstacles = sc.make_world(rng)
    if rng.uniform() < WILD_START_FRACTION:
        # "wild start": anywhere on the map (corners too), drones scattered up to
        # 25 m apart. This creates lone drones and corner situations, which a
        # neat start never shows the network.
        start = rng.uniform(10, sc.WORLD_SIZE - 10, size=2)
        positions, velocities = sc.make_swarm(rng, start, rng.uniform(8, 25))
    else:
        positions, velocities = sc.make_swarm(rng, waypoints[0])
    k = 1
    X_rows = []
    y_rows = []

    for step in range(n_steps):
        goal = waypoints[k]

        # what would the teacher do, for every drone?  (+ record it)
        teacher = []
        for i in range(sc.N_DRONES):
            neighbours = sc.get_neighbours(i, positions)
            X_rows.append(sc.extract_features(i, positions, velocities,
                                              goal, obstacles, neighbours))
            a = sc.rule_acceleration(i, positions, velocities, goal, obstacles, neighbours)
            y_rows.append(a)
            teacher.append(a)

        # who actually flies?
        if model is None:
            applied = []
            for i in range(sc.N_DRONES):
                noise = rng.normal(0.0, noise_std, size=2)
                applied.append(sc.limit(teacher[i] + noise, sc.MAX_ACCEL))
        else:
            applied = sc.network_accelerations(model, positions, velocities, goal, obstacles)

        positions, velocities = sc.move_drones(positions, velocities, applied)
        k, reached = sc.update_waypoint(k, positions, waypoints)

    return X_rows, y_rows


def record_many(rng, n_episodes, first_episode_id, model=None, noise_std=0.0, label=""):
    X_all, y_all, ep_all = [], [], []
    start = time.time()
    for e in range(n_episodes):
        X_rows, y_rows = record_episode(rng, model, noise_std)
        X_all += X_rows
        y_all += y_rows
        ep_all += [first_episode_id + e] * len(X_rows)
        if (e + 1) % 5 == 0 or e + 1 == n_episodes:
            print("   %s episode %d/%d  (%.0f s)" % (label, e + 1, n_episodes, time.time() - start))
    return np.array(X_all), np.array(y_all), np.array(ep_all)


# =============================================================================
# STAGE 2: build and train the network
# =============================================================================

def emphasise_hard_rows(X, y):
    """
    Near-obstacle moments are rare (most of the time drones fly in open air),
    but they are where mistakes are most costly. Gradient descent mostly listens
    to the COMMON rows, so we repeat the rare, important rows HARD_ROW_REPEATS
    times. It's like a flight student practising emergency drills more often
    than they would happen in real flights.
    A row is "hard" if the nearest obstacle's surface is within OBSTACLE_RANGE.
    """
    dx = X[:, sc.FEATURE_NAMES.index("obs0_dx")]
    dy = X[:, sc.FEATURE_NAMES.index("obs0_dy")]
    r = X[:, sc.FEATURE_NAMES.index("obs0_r")]
    gap = np.sqrt(dx * dx + dy * dy) - r
    hard = gap < sc.OBSTACLE_RANGE
    X_parts = [X]
    y_parts = [y]
    for n in range(HARD_ROW_REPEATS - 1):
        X_parts.append(X[hard])
        y_parts.append(y[hard])
    print("   %.0f%% of rows are near an obstacle; repeating them %dx"
          % (100 * np.mean(hard), HARD_ROW_REPEATS))
    return np.vstack(X_parts), np.vstack(y_parts)


def make_model():
    """
    A Pipeline chains two steps so they always happen together:
      1. StandardScaler: rescales every input to mean 0, spread 1.
         Without it, "distance to wall" (0..100) would drown out
         "present-flag" (0 or 1), and training would struggle.
      2. MLPRegressor: the neural network itself.
    """
    network = MLPRegressor(
        hidden_layer_sizes=HIDDEN_LAYERS,
        activation="relu",
        solver="adam",              # a smart version of gradient descent
        learning_rate_init=0.001,   # how big each nudge of the weights is
        batch_size=256,             # weights are nudged after every 256 rows
        max_iter=100,               # at most 100 passes ("epochs") over the data
        early_stopping=True,        # keep 10% aside; stop when it stops improving
        n_iter_no_change=6,
        random_state=SEED,
    )
    return Pipeline([("scaler", StandardScaler()), ("mlp", network)])


def evaluate_offline(model, X_test, y_test, title):
    """How well does the student predict the teacher on flights it never saw?"""
    prediction = model.predict(X_test)
    r2 = r2_score(y_test, prediction)
    mae = mean_absolute_error(y_test, prediction)
    print("   %-22s test R^2 = %.3f   MAE = %.3f m/s^2" % (title, r2, mae))
    return prediction, r2, mae


# =============================================================================
# Closed-loop test: does the student actually FLY well?
# =============================================================================

def flight_test(brain, seeds, n_steps=400):
    """
    Fly real closed-loop flights and measure what matters:
      waypoints   : rally points reached (more = better)
      collisions  : drone-pair steps closer than 1 m (fewer = better)
      hits        : drone steps inside an obstacle (fewer = better, 0 = goal)
      longest_lost: longest time (s) any drone stayed >25 m from the swarm
    brain = None means the rules fly.
    """
    totals = {"waypoints": 0, "collisions": 0, "hits": 0, "longest_lost": 0.0}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        waypoints, obstacles = sc.make_world(rng)
        positions, velocities = sc.make_swarm(rng, waypoints[0])
        k = 1
        lost_streak = [0] * sc.N_DRONES
        for step in range(n_steps):
            if brain is None:
                acc = sc.all_rule_accelerations(positions, velocities, waypoints[k], obstacles)
            else:
                acc = sc.network_accelerations(brain, positions, velocities, waypoints[k], obstacles)
            positions, velocities = sc.move_drones(positions, velocities, acc)
            k, reached = sc.update_waypoint(k, positions, waypoints)
            if reached:
                totals["waypoints"] += 1
            m = sc.swarm_metrics(positions, velocities, obstacles)
            totals["collisions"] += m["collisions"]
            totals["hits"] += m["obstacle_hits"]
            # the median position ignores a lost drone, unlike the average
            middle = np.median(np.array(positions), axis=0)
            for i in range(sc.N_DRONES):
                if sc.length(positions[i] - middle) > 25:
                    lost_streak[i] += 1
                else:
                    lost_streak[i] = 0
                totals["longest_lost"] = max(totals["longest_lost"], lost_streak[i] * sc.DT)
    return totals


def flight_score(t):
    """
    One number to rank pilots (LOWER = better). The weights say what we care
    about most: obstacle hits are the worst, then lost drones, then missed
    waypoints, then near-misses.
    """
    return 10 * t["hits"] + 2 * t["longest_lost"] - 30 * t["waypoints"] + t["collisions"]


def print_flight(name, t):
    print("      %-22s waypoints %3d | collisions %4d | obstacle hits %4d | longest lost %4.0f s | score %7.1f"
          % (name, t["waypoints"], t["collisions"], t["hits"], t["longest_lost"], flight_score(t)))


# =============================================================================
# MAIN
# =============================================================================

def main():
    rng = np.random.default_rng(SEED)
    total_start = time.time()

    print("\n[1/4] Recording the teacher (rules + noise injection)...")
    X, y, episode = record_many(rng, N_EPISODES, 0, None, NOISE_STD, "teacher")
    print("   dataset: X", X.shape, " y", y.shape)

    # split BY EPISODE: the last 20% of the episodes are the test set
    n_test = max(1, int(N_EPISODES * TEST_FRACTION))
    test_mask = episode >= N_EPISODES - n_test
    X_train, y_train = X[~test_mask], y[~test_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    np.savez("data/swarm_dataset.npz", X=X.astype(np.float32), y=y.astype(np.float32),
             episode=episode, feature_names=np.array(sc.FEATURE_NAMES))
    print("   train rows %d | test rows %d | saved data/swarm_dataset.npz"
          % (len(X_train), len(X_test)))

    print("\n[2/4] Training the neural network %s ..." % (HIDDEN_LAYERS,))
    t = time.time()
    model = make_model()
    X_fit, y_fit = emphasise_hard_rows(X_train, y_train)
    model.fit(X_fit, y_fit)
    mlp = model.named_steps["mlp"]
    print("   trained for %d epochs in %.0f s" % (mlp.n_iter_, time.time() - t))
    loss_curves = [mlp.loss_curve_]

    print("\n[3/4] Testing on flights the network has never seen...")
    prediction, r2, mae = evaluate_offline(model, X_test, y_test, "behaviour cloning:")
    print("   flight test on %d new worlds (%d s each):" % (len(VALIDATION_SEEDS), 40))
    print_flight("rules (the teacher)", flight_test(None, VALIDATION_SEEDS))
    result = flight_test(model, VALIDATION_SEEDS)
    print_flight("network, no DAgger", result)
    best_model = model
    best_score = flight_score(result)
    best_name = "no DAgger"
    best_prediction = prediction

    print("\n[4/4] DAgger: let the student fly, let the teacher correct it...")
    next_id = N_EPISODES
    for round_number in range(1, DAGGER_ROUNDS + 1):
        X_new, y_new, ep_new = record_many(rng, DAGGER_EPISODES, next_id, model, 0.0,
                                           "DAgger round %d" % round_number)
        next_id += DAGGER_EPISODES
        X_train = np.vstack([X_train, X_new])        # AGGREGATE: old data + new data
        y_train = np.vstack([y_train, y_new])
        t = time.time()
        model = make_model()
        X_fit, y_fit = emphasise_hard_rows(X_train, y_train)
        model.fit(X_fit, y_fit)
        print("   retrained on %d rows in %.0f s" % (len(X_train), time.time() - t))
        loss_curves.append(model.named_steps["mlp"].loss_curve_)
        prediction, r2, mae = evaluate_offline(model, X_test, y_test,
                                               "after DAgger round %d:" % round_number)
        result = flight_test(model, VALIDATION_SEEDS)
        print_flight("network, DAgger %d" % round_number, result)
        if flight_score(result) < best_score:
            best_model = model
            best_score = flight_score(result)
            best_name = "DAgger round %d" % round_number
            best_prediction = prediction

    # note: DAgger keeps collecting data with the LATEST student, but we SAVE the
    # best flyer seen so far
    model = best_model
    prediction = best_prediction
    joblib.dump(model, "models/swarm_brain.joblib")
    print("\nBest flyer: %s (score %.1f). Saved models/swarm_brain.joblib" % (best_name, best_score))

    # ---------------- plots ----------------
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for n in range(len(loss_curves)):
        name = "initial" if n == 0 else "DAgger round %d" % n
        axes[0].plot(loss_curves[n], label=name)
    axes[0].set_title("Learning curve (lower = better)")
    axes[0].set_xlabel("epoch (one pass over the data)")
    axes[0].set_ylabel("training loss (squared error / 2)")
    axes[0].legend()

    # predicted vs true: points on the diagonal line = perfect prediction
    sample = np.random.default_rng(0).choice(len(y_test), size=min(4000, len(y_test)),
                                             replace=False)
    for c in range(2):
        a = axes[c + 1]
        a.scatter(y_test[sample, c], prediction[sample, c], s=3, alpha=0.3)
        a.plot([-4, 4], [-4, 4], color="red", linewidth=1)
        a.set_xlabel("teacher (rules) a%s  [m/s^2]" % "xy"[c])
        a.set_ylabel("student (network) a%s  [m/s^2]" % "xy"[c])
        a.set_title("Predicted vs true a%s  (R^2 = %.3f)"
                    % ("xy"[c], r2_score(y_test[:, c], prediction[:, c])))
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig("figures/training_results.png", dpi=120)
    print("Saved figures/training_results.png")
    print("Total time: %.1f minutes" % ((time.time() - total_start) / 60))
    print("Next: python3 3_ai_vs_rules.py")
    plt.show()


if __name__ == "__main__":
    main()
