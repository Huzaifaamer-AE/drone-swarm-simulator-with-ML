# Drone Swarm Simulator + Neural Network Pilot

A 2D simulation of a 20-drone swarm, built with only Python, NumPy, matplotlib and scikit-learn.

1. The drones fly with **hand-written rules** (flocking, goal seeking, obstacle avoidance).
2. A **neural network** learns to fly by watching those rules (imitation learning), and is then improved with **DAgger**.
3. An **IsolationForest** finds a drone whose motor secretly breaks mid-flight.

---

## 1. How to run it

Open **Terminal** and go to the project folder:

```bash
cd ~/Desktop/drone_swarm_project
```

Then run the scripts **in this order**:

| # | Command | Time (approx.) | What happens |
|---|---|---|---|
| 1 | `python3 1_run_swarm.py` | runs until you close it | Watch the rule-based swarm. **Click on the map** to send it somewhere. |
| 2 | `python3 2_train_brain.py` | 7 to 11 min | Records data, trains the neural network, improves it with 3 DAgger rounds, flight-tests every version and saves the best one. |
| 3 | `python3 3_ai_vs_rules.py` | about 1 min of numbers, then animation | Rules vs neural network side by side, plus a live view inside the network. |
| 4 | `python3 4_fault_detection.py` | about 1 min | Finds the drone with the broken motor. Close the plot to see the replay. |

Script 3 needs script 2 to have run first (it loads `models/swarm_brain.joblib`).
Scripts 1 and 4 work on their own.

**To test script 2 quickly**, open it and set `QUICK_MODE = True` (it then takes about 30 s, but the network will fly worse).

**To turn on the safety shield**, set `SAFETY_SHIELD = True` at the top of script 3 (see 4.10).

**To save an animation as a GIF**, set `SAVE_GIF = True` at the top of scripts 1, 3 or 4.

---

## 2. Files

```
drone_swarm_project/
├── swarm_core.py          the engine: settings, rules, physics, world, ML inputs, metrics
├── 1_run_swarm.py         rule-based swarm, animated, click-to-move goal
├── 2_train_brain.py       imitation learning: record -> train MLP -> test -> DAgger
├── 3_ai_vs_rules.py       comparison table + side-by-side animation + live network view
├── 4_fault_detection.py   faulty drone + IsolationForest anomaly detection
├── README.md              this file
├── data/                  created by script 2: swarm_dataset.npz (about 70 MB)
├── models/                created by script 2: swarm_brain.joblib (under 1 MB)
└── figures/               created by scripts 2 and 4: plots (and GIFs if you turn them on)
```

`swarm_core.py` is never run directly. All four scripts import it, so they all use **exactly the same physics**.
If the network learned in one world and flew in a slightly different one, the comparison would be meaningless.

---

## 3. What you should see

**Script 1:** blue arrows on a dark "radar" map. They start scattered, form a flock, patrol four waypoints (gold dots, the current one is a star) and flow around grey obstacles. The dashed rings around obstacles are where drones start reacting. The title shows time, the closest pair of drones, *polarisation* (1.0 = everyone flies the same way) and a collision count.

**Script 2** prints something like this (your exact numbers will differ slightly):
```
rules (the teacher)  waypoints 12 | collisions  60 | obstacle hits  0 | longest lost 8 s
network, no DAgger   waypoints 12 | collisions 112 | obstacle hits 57 | ...   <- clips obstacles
network, DAgger 1    waypoints 12 | collisions  93 | obstacle hits 46 | ...
network, DAgger 2    ...
network, DAgger 3    waypoints 12 | collisions  80 | obstacle hits  9 | ...   <- much better
Best flyer: DAgger round 3. Saved models/swarm_brain.joblib
```
Every version is **flight-tested on 12 worlds** and the best *flyer* is saved, not the best R². R² stays around 0.6. That's fine: the flight test is what counts.
and saves `figures/training_results.png` (learning curve + predicted-vs-true scatter plots).

**Script 3:** a table comparing three pilots on 10 new worlds:
```
TOTAL  rules            14               75                   0
TOTAL  network          13              104                   0
TOTAL  shielded         14               75                   0
Shield took over 4.5% of the time (the network flew the other 95.5%)
```
then three panels:
the rules swarm (blue), the network swarm (orange) in the same world, and the network's 174 neurons lighting up live for the circled drone, with "network says" vs "teacher says".

**Script 4:**
```
Test flight: drone 18 secretly breaks at t = 20 s
   A) with motor residual       detected after 2.5 s | confirmed false alarms: 0
   B) position+velocity only    NOT detected
```
plus a score plot (the red line drops below the alarm threshold right after the fault in plot A) and a replay where flagged drones turn red.

---

## 4. The ideas, explained

### 4.1 Steering vectors (Reynolds "Boids", 1987)
Each rule answers "which way would I like to fly?". The output is a **correction**: an acceleration.
For example, alignment's correction is *(neighbours' average velocity − my velocity)*. If I already match them, the correction is zero.
Because rules output accelerations (forces), not new velocities, drones turn smoothly like real vehicles.

### 4.2 The six rules (`swarm_core.py`, section 4)
| Rule | Plain words | Maths |
|---|---|---|
| Separation | don't crash into neighbours | push away from each drone within 4 m, harder the closer it is: (4 − d)/d |
| Alignment | fly like your friends | average neighbour velocity − my velocity |
| Cohesion | stay with the group | spring towards neighbours' centre: 0.4 × (centre − me) |
| Goal seeking | go to the target, brake on arrival | desired speed = 4 × min(1, distance/10) towards the goal |
| Obstacle avoidance | steer around circles | push away + slide around **towards the goal's side**, starting 8 m from the surface |
| Walls | stay in the arena | push back within 5 m of an edge |

Total: `a = limit(2.0·sep + 1.0·ali + 0.8·coh + 1.0·goal + 4.0·obs + 2.0·wall, 4 m/s²)`

### 4.3 Emergent behaviour
No drone knows the plan or sees the whole swarm (only drones within 10 m). The flock *emerges* from local rules, the same way bird flocks and fish schools work. Real swarm drones use this idea because it has no single point of failure.

### 4.3b Rally points
The swarm only moves on to the next waypoint when **18 of 20 drones** have arrived (within 12 m). Each drone only sees 10 m, so a straggler cut off by an obstacle has nothing pulling it back. Waiting at each waypoint lets it catch up, and the swarm re-forms there.

### 4.4 Physics: Euler integration
Every 0.1 s: `v = v + a·dt`, then `p = p + v·dt`. That's first-year kinematics, done in small steps.
**All accelerations are computed first, then all drones move.** Updating drones one by one would make later drones react to the "future" positions of earlier ones.

### 4.5 What the neural network sees: 44 numbers
A network needs a fixed number of inputs, but a drone can have 0 or 19 neighbours. So each drone is described from its own point of view:
own velocity (2), vector to goal (2), neighbour summary (5), 5 nearest neighbours × 5 (25), 2 nearest obstacles × 3 (6), wall distances (4).
Empty neighbour slots get a **present-flag = 0**, otherwise "zeros" would look like a drone sitting on top of you.

### 4.6 What MLPRegressor learns
Layers: **44 inputs → 64 neurons → 64 neurons → 2 outputs (ax, ay)**.
Each neuron computes `relu(w₁x₁ + w₂x₂ + … + b)`, where `relu(z) = max(0, z)`.
Training adjusts about 7,000 weights `w` and biases `b` so the outputs match the teacher, using **gradient descent** (the Adam variant): measure the error, nudge every weight in the direction that reduces it, and repeat over hundreds of thousands of examples.
Script 3 does this maths **by hand** (`forward_pass`) and checks it matches sklearn, so you can see it's just multiplication, addition and `max(0, ·)`.

### 4.7 Testing honestly
- **Split by episode, not by row.** Neighbouring time steps are near-copies, so a random split leaks test data into training.
- **R²:** 1.0 = perfect, 0 = no better than always guessing the average. **MAE:** average error in m/s².
- **StandardScaler:** rescales every input to mean 0 and spread 1, so "wall distance (0–10)" doesn't drown out "present-flag (0/1)".

### 4.8 Compounding error and DAgger
A student that has only seen perfect flying panics after its first mistake: a small error leads to an unfamiliar situation, which leads to a bigger error. That's why the first network clips obstacles even with a decent R².
Two fixes are used:
- **Noise injection:** while recording, drones are pushed slightly off course, but the label stays the teacher's *correct* answer, so the student sees recovery examples.
- **DAgger** (Ross et al., 2011): the *student* flies, the teacher labels what it *should* have done in the states the student actually visited, and these are added to the data before retraining. In our run, obstacle hits went from 24 to 0.

### 4.8b Making training harder on purpose
- **Wild starts:** 30% of training flights start anywhere on the map (including corners) with drones scattered up to 25 m apart, so the network practises lone-drone and corner situations.
- **Hard-row emphasis:** rows where a drone is near an obstacle are shown 3 times, because mistakes there cost the most.
- **Keep the best flyer:** every version is flight-tested on 12 worlds, and the best score wins (obstacle hits count 10×, lost seconds 2×, waypoints −30 each, collisions 1×).

### 4.9 IsolationForest (anomaly detection)
It learns "normal" from healthy flights only, with no labels and no fault examples. Random trees keep splitting the data; points far from the crowd get isolated in few splits, so they get a low score and are flagged as anomalies.
The key feature is the **residual**: *commanded* acceleration vs *measured* acceleration. A broken motor can hide its effect on the flight path (the rules compensate), but it can't hide the gap between what it was told and what it did. That's why detector B (radar view only) misses it.
**Debouncing:** an alarm only fires after 3 weird windows in a row (1.5 s). This cut false alarms from 13 to 2 in testing.

### 4.10 The safety shield (runtime assurance)
A neural network can't be *proven* safe; it can only be tested. Real autonomous aircraft therefore pair a clever but unproven controller with a simple, verified one (the "Simplex architecture"). With `SAFETY_SHIELD = True`, the network flies, but for any drone within 3 m of an obstacle, 2 m of a wall, 1.5 m of another drone, or with no neighbours at all, the rules take over **for that drone, for that moment only**.
On 20 test worlds: **0 obstacle hits, the same near-misses as the rules, and the network still flew about 96% of the time.**

---

## 5. What went wrong while building this (and what it teaches)

These problems actually happened during development. Each fix is now in the code with a comment.

| Problem | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| Drones clipped obstacles | 239 obstacle-hit steps | Other rules "outvoted" obstacle avoidance | Larger obstacle weight (4.0), react earlier (8 m) | Safety needs priority |
| Network learned nothing | test R² = −0.11 | Rules pulled at full strength even 0.5 m from the target, so the direction flipped randomly | Made separation, alignment and cohesion **smooth** (spring-like) | A model can only learn a smooth-enough function |
| Network couldn't see the group | low R² | Rules average over ~15 neighbours, inputs only showed 5 | Added a 5-number **neighbour summary** | No model can learn what its inputs don't contain |
| Priority-budget combination | R² ≈ 0.3 | Very jumpy output | Back to a smooth weighted sum | Pick a teacher that *can* be imitated |
| Obstacle side-flip | biggest errors near obstacles | Sideways push flipped left/right instantly | Sideways push proportional to sideways speed | Same as above |
| Memorising worlds | big train/test gap | Raw distances like "goal is 73 m away" | Capped inputs at a sensor range | Remove shortcuts |
| More data | R² 0.16 → 0.63 | Too few different worlds | 60 recorded flights | Variety of data matters |
| Drones stuck behind obstacles | groups separated for most of a flight (rules too!) | Sideways push was zero when flying dead-centre at an obstacle | Slide towards the goal's side, plus a small bias | Fix the teacher before blaming the student |
| "Roundabout" attempt | waypoints 36 → 26 | Always anticlockwise sent half the swarm the long way | Undone | Measure every change, undo what doesn't help |
| Stragglers left behind | lone drones lost for 30+ s | Swarm moved on before everyone arrived | Rally points (18 of 20 must arrive) | Mission logic matters too |
| Best R² ≠ best flyer | R² 0.73 version hit obstacles 76 times | Offline score doesn't measure compounding error | Flight-test every version, keep the best flyer | Test what you actually care about |
| Network fails in rare situations | 59 hits in 7 of 20 worlds | Too few corner/scattered/near-obstacle examples | Wild starts + repeating hard rows | → 10 hits in 1 of 20 worlds |
| Never 100% guaranteed | 1 world still has a few hits | Learned controllers can't be proven safe | Optional safety shield | → 0 hits, network still flies ~96% of the time |

**Final result on 20 worlds it never saw:**

| Pilot | Waypoints | Collision-steps | Obstacle-hit-steps |
|---|---|---|---|
| Rules (teacher) | 41 | 145 | 0 |
| Neural network | 40 | 185 | 10 (1 world) |
| Network + shield | 40 | 145 | 0 |

Imitation isn't a perfect copy (R² ≈ 0.6), but the network flies almost as well as the rules, and with the shield it matches them while still doing about 96% of the flying.

---

## 6. Experiments to try

Change one setting at a time and see what happens (they're all at the top of the files):

- `swarm_core.py`: `W_COHESION = 0` (the flock falls apart), `W_SEPARATION = 0` (pile-ups), `W_ALIGNMENT = 0` (messy flight), `PERCEPTION_RADIUS = 4` (short-sighted drones), `N_DRONES = 40`.
  ⚠️ After changing `swarm_core.py`, **re-run script 2**, because the network learned the old rules.
- `2_train_brain.py`: `HIDDEN_LAYERS = (16,)` (tiny brain) or `(128, 128)`; `NOISE_STD = 0`; `DAGGER_ROUNDS = 0`. Compare the closed-loop tables.
- `3_ai_vs_rules.py`: `SEED`, and `WATCHED_DRONE` to look inside a different drone's network.
- `4_fault_detection.py`: `FAULT_DRIFT = 0.3` (subtler fault), `CONFIRM_WINDOWS = 1` (more false alarms).

**Bigger ideas for later:** an interceptor drone that chases the swarm (add an "evade" rule), a wind field, random communication loss between drones, a 3D version (all maths works with length-3 vectors), or training the network on body-frame inputs (x = "straight ahead").

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `zsh: command not found: python` | Use `python3` (macOS). |
| `ModuleNotFoundError` | `python3 -m pip install numpy matplotlib scikit-learn` |
| `No trained model found` | Run `python3 2_train_brain.py` first. |
| Window opens but nothing moves | Run from Terminal, not by double-clicking. In Jupyter, animations need extra setup, so use Terminal. |
| Script 2 is too slow | `QUICK_MODE = True` to test, or reduce `N_EPISODES` / `DAGGER_ROUNDS`. |
| `ConvergenceWarning` in script 2 | Harmless: training hit its 100-epoch limit while still improving slightly. |
| Script 3 network flies badly | You changed `swarm_core.py` after training. Re-run script 2. |
