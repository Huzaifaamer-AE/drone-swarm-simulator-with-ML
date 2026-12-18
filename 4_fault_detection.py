"""
4_fault_detection.py  -  CATCH THE DRONE WITH THE BROKEN MOTOR
===============================================================
Run:   python3 4_fault_detection.py          (about 1 minute)

The story
---------
Halfway through a flight (at t = 20 s), one drone - we don't say which - gets
a damaged motor:
    actual acceleration = 0.5 x commanded acceleration  +  a constant sideways drift
It still tries to follow the swarm, so it does NOT look obviously broken.
Can a machine spot it, without ever having seen a broken drone before?

The method: ANOMALY DETECTION with IsolationForest
--------------------------------------------------
1. Fly many HEALTHY flights. Every 0.5 s, describe each drone's last 2 seconds
   with a few numbers (a "window"):
     residual      : average |measured acceleration - commanded acceleration|
                     "I told the motors to do X, but the drone did Y"
                     (this is how real aircraft health monitoring works)
     disagreement  : how different my velocity is from my neighbours' average
     speed_std     : how much my speed wobbles
     turn_rate     : how fast my heading changes (radians per second)
2. Train IsolationForest on healthy windows ONLY. No labels, no examples of faults.
3. On a new flight, every window gets an "anomaly score". Low score = weird.

How IsolationForest works (in plain words)
------------------------------------------
It builds many random decision trees. Each tree keeps cutting the data with
random splits ("is residual < 0.3?") until every point is alone.
Normal points sit in a crowd, so it takes MANY cuts to isolate one.
Weird points sit far from the crowd, so a FEW cuts isolate them.
Average number of cuts needed -> anomaly score. Few cuts = anomaly.

Experiment
----------
We train two detectors:
  A) with the residual  (needs the motor commands: the "insider" view)
  B) without it, using ONLY position and velocity (the "outsider" view, like
     watching the swarm on radar)
and compare how fast each catches the faulty drone, and how many false alarms
they raise on healthy drones.

Output:  figures/fault_scores.png  and a replay animation with the flagged drone in red.
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from sklearn.ensemble import IsolationForest

import swarm_core as sc

N_HEALTHY_FLIGHTS = 12
FLIGHT_STEPS = 600          # 60 s per flight
FAULT_START_STEP = 200      # fault begins at t = 20 s
FAULT_GAIN = 0.5            # motor only delivers 50% of what it is asked
FAULT_DRIFT = 0.8           # m/s^2 constant sideways push
WINDOW = 20                 # 20 steps = 2 s per window
STRIDE = 5                  # a new window every 0.5 s
FALSE_ALARM_RATE = 0.005    # threshold: only 0.5% of healthy windows score lower
CONFIRM_WINDOWS = 3         # alarm only after 3 weird windows IN A ROW (1.5 s)
TEST_SEED = 777
SAVE_GIF = False

os.makedirs("figures", exist_ok=True)


# =============================================================================
# 1. Flying, with an optional faulty drone, and logging everything
# =============================================================================

def fly_and_log(seed, faulty_drone=None):
    """
    Returns a log dictionary of NumPy arrays, shape (steps, N_DRONES, ...):
      pos, vel, commanded, measured (accelerations), disagreement
    """
    rng = np.random.default_rng(seed)
    waypoints, obstacles = sc.make_world(rng)
    positions, velocities = sc.make_swarm(rng, waypoints[0])
    k = 1
    drift_direction = sc.unit(rng.normal(size=2))

    log = {"pos": [], "vel": [], "commanded": [], "measured": [], "disagreement": []}
    for step in range(FLIGHT_STEPS):
        commanded = sc.all_rule_accelerations(positions, velocities, waypoints[k], obstacles)

        # what the motors ACTUALLY deliver
        actual = []
        for i in range(sc.N_DRONES):
            if i == faulty_drone and step >= FAULT_START_STEP:
                actual.append(FAULT_GAIN * commanded[i] + FAULT_DRIFT * drift_direction)
            else:
                actual.append(commanded[i])

        # disagreement with neighbours (computed BEFORE moving)
        disagreement = []
        for i in range(sc.N_DRONES):
            neighbours = sc.get_neighbours(i, positions)
            if len(neighbours) == 0:
                disagreement.append(0.0)
            else:
                avg = np.zeros(2)
                for pair in neighbours:
                    avg = avg + velocities[pair[1]]
                avg = avg / len(neighbours)
                disagreement.append(sc.length(velocities[i] - avg))

        new_p, new_v = sc.move_drones(positions, velocities, actual)

        # "measured" acceleration = what an onboard sensor would see:
        # change in velocity divided by time
        measured = []
        for i in range(sc.N_DRONES):
            measured.append((new_v[i] - velocities[i]) / sc.DT)

        log["pos"].append(np.array(positions))
        log["vel"].append(np.array(velocities))
        log["commanded"].append(np.array(commanded))
        log["measured"].append(np.array(measured))
        log["disagreement"].append(np.array(disagreement))

        positions, velocities = new_p, new_v
        k, reached = sc.update_waypoint(k, positions, waypoints)

    for key in log:
        log[key] = np.array(log[key])
    log["obstacles"] = obstacles
    return log


# =============================================================================
# 2. Turning a log into windows of features
# =============================================================================

def window_features(log):
    """
    Returns (features, window_end_times, drone_ids).
    features has 4 columns: residual, disagreement, speed_std, turn_rate
    """
    rows, times, drones = [], [], []
    n_steps = log["vel"].shape[0]
    for start in range(0, n_steps - WINDOW + 1, STRIDE):
        end = start + WINDOW
        for i in range(sc.N_DRONES):
            residual_sum = 0.0
            turn_sum = 0.0
            speeds = []
            for t in range(start, end):
                residual_sum += sc.length(log["measured"][t, i] - log["commanded"][t, i])
                v = log["vel"][t, i]
                speeds.append(sc.length(v))
                if t > start:
                    previous = log["vel"][t - 1, i]
                    angle_now = math.atan2(v[1], v[0])
                    angle_before = math.atan2(previous[1], previous[0])
                    change = angle_now - angle_before
                    # keep the change between -pi and pi (359 deg -> 1 deg is a 2 deg turn)
                    change = (change + math.pi) % (2 * math.pi) - math.pi
                    turn_sum += abs(change)
            rows.append([residual_sum / WINDOW,
                         float(np.mean(log["disagreement"][start:end, i])),
                         float(np.std(speeds)),
                         turn_sum / ((WINDOW - 1) * sc.DT)])
            times.append(end * sc.DT)
            drones.append(i)
    return np.array(rows), np.array(times), np.array(drones)


FEATURE_SETS = {
    "A) with motor residual": [0, 1, 2, 3],
    "B) position+velocity only": [1, 2, 3],
}


def main():
    print("Flying %d healthy flights to learn what 'normal' looks like..." % N_HEALTHY_FLIGHTS)
    healthy = []
    for f in range(N_HEALTHY_FLIGHTS):
        features, times, drones = window_features(fly_and_log(seed=100 + f))
        healthy.append(features)
    healthy = np.vstack(healthy)
    print("   %d healthy windows" % len(healthy))

    faulty_drone = int(np.random.default_rng(TEST_SEED).integers(0, sc.N_DRONES))
    print("Test flight: drone %d secretly breaks at t = %.0f s" % (faulty_drone, FAULT_START_STEP * sc.DT))
    test_log = fly_and_log(TEST_SEED, faulty_drone)
    test_features, test_times, test_drones = window_features(test_log)
    fault_time = FAULT_START_STEP * sc.DT

    results = {}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for plot_index, name in enumerate(FEATURE_SETS):
        columns = FEATURE_SETS[name]
        detector = IsolationForest(n_estimators=200, random_state=0)
        detector.fit(healthy[:, columns])

        # threshold: the score below which only 0.5% of HEALTHY windows fall
        threshold = np.percentile(detector.score_samples(healthy[:, columns]),
                                  100 * FALSE_ALARM_RATE)
        scores = detector.score_samples(test_features[:, columns])
        weird = scores < threshold

        # DEBOUNCING: one weird window can be a gust or a tight turn. Real alarm
        # systems wait until the problem PERSISTS, to avoid crying wolf.
        flagged = np.zeros(len(scores), dtype=bool)
        for i in range(sc.N_DRONES):
            streak = 0
            for n in np.where(test_drones == i)[0]:     # this drone's windows, in time order
                if weird[n]:
                    streak += 1
                else:
                    streak = 0
                if streak >= CONFIRM_WINDOWS:
                    flagged[n] = True

        # detection delay = first flag on the faulty drone after the fault started
        delay = None
        for n in range(len(scores)):
            if test_drones[n] == faulty_drone and flagged[n] and test_times[n] > fault_time:
                delay = test_times[n] - fault_time
                break
        false_alarms = 0
        for n in range(len(scores)):
            healthy_window = (test_drones[n] != faulty_drone) or (test_times[n] <= fault_time)
            if flagged[n] and healthy_window:
                false_alarms += 1
        results[name] = {"scores": scores, "flagged": flagged, "threshold": threshold}

        if delay is None:
            print("   %-28s NOT detected | false alarms: %d (single weird windows: %d)"
                  % (name, false_alarms, int(np.sum(weird))))
        else:
            print("   %-28s detected after %.1f s | confirmed false alarms: %d (single weird windows: %d)"
                  % (name, delay, false_alarms, int(np.sum(weird))))

        ax = axes[plot_index]
        for i in range(sc.N_DRONES):
            mask = test_drones == i
            if i == faulty_drone:
                ax.plot(test_times[mask], scores[mask], color="red", linewidth=2.5,
                        label="faulty drone %d" % i, zorder=3)
            else:
                ax.plot(test_times[mask], scores[mask], color="grey", alpha=0.4, linewidth=1)
        ax.axhline(threshold, color="black", linestyle="--", label="alarm threshold")
        ax.axvline(fault_time, color="orange", linestyle=":", linewidth=2, label="fault starts")
        ax.set_title(name)
        ax.set_ylabel("anomaly score\n(lower = weirder)")
        ax.legend(loc="lower left")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    fig.savefig("figures/fault_scores.png", dpi=120)
    print("Saved figures/fault_scores.png  (close the window to see the replay)")
    plt.show()

    # ---------------- replay animation with detector A ----------------
    best = results["A) with motor residual"]
    flag_time = {}
    for n in range(len(best["scores"])):
        if best["flagged"][n] and test_drones[n] not in flag_time:
            flag_time[int(test_drones[n])] = test_times[n]

    fig2, ax = plt.subplots(figsize=(7, 7))
    ax.set_xlim(0, sc.WORLD_SIZE)
    ax.set_ylim(0, sc.WORLD_SIZE)
    ax.set_aspect("equal")
    ax.set_facecolor("#0b1622")
    for obstacle in test_log["obstacles"]:
        ax.add_patch(plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color="#5b6b7a"))
    dots = ax.scatter(test_log["pos"][0, :, 0], test_log["pos"][0, :, 1], s=40)
    title = ax.set_title("")

    def update(frame):
        step = frame * 2                       # play at 2x speed
        if step >= FLIGHT_STEPS:
            step = FLIGHT_STEPS - 1
        t = step * sc.DT
        dots.set_offsets(test_log["pos"][step])
        colours = []
        for i in range(sc.N_DRONES):
            if i in flag_time and t >= flag_time[i]:
                colours.append("red")
            else:
                colours.append("#4fc3f7")
        dots.set_color(colours)
        status = "fault active (hidden)" if step >= FAULT_START_STEP else "all healthy"
        flagged_now = []
        for i in flag_time:
            if t >= flag_time[i]:
                flagged_now.append(i)
        title.set_text("t = %.1f s | %s | flagged: %s" % (t, status, flagged_now))
        return [dots, title]

    frames = FLIGHT_STEPS // 2
    if SAVE_GIF:
        anim = FuncAnimation(fig2, update, frames=frames, interval=50)
        anim.save("figures/fault_replay.gif", writer=PillowWriter(fps=20))
        print("Saved figures/fault_replay.gif")
    else:
        anim = FuncAnimation(fig2, update, frames=frames, interval=40, repeat=False)  # keep 'anim'!
        plt.show()


if __name__ == "__main__":
    main()
