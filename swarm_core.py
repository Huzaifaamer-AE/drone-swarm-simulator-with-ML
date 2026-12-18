"""
swarm_core.py  -  THE ENGINE OF THE DRONE SWARM SIMULATOR
==========================================================

You never run this file directly. The other scripts import it:

    1_run_swarm.py        -> watch the rule-based swarm fly
    2_train_brain.py      -> record data and train the neural network
    3_ai_vs_rules.py      -> neural network vs rules, side by side
    4_fault_detection.py  -> find a drone with a broken motor

Everything that describes "how the world works" lives here, so that all four
scripts use exactly the same physics. If the physics changed between scripts,
the neural network would be learning one world and flying in another.

HOW A DRONE IS STORED
---------------------
We use NO classes, only plain Python lists:

    positions[i]   = numpy array [x, y]     (metres)
    velocities[i]  = numpy array [vx, vy]   (metres per second)

We use NumPy arrays (not plain lists) for each vector only because NumPy lets
us write  a + b  and  3 * a  and get proper vector maths. With plain lists,
[1, 2] + [3, 4] would give [1, 2, 3, 4], which is not what we want.

THE BIG IDEA: STEERING (Craig Reynolds, "Boids", 1987)
------------------------------------------------------
Every rule answers one question: "which way would I LIKE to fly?"
That gives a desired velocity. The rule's output (the "steering vector") is

    steer = desired_velocity - current_velocity      (then capped in size)

Think of it as "the correction I need". If you already fly the way you want,
the correction is zero. Because steer is an ACCELERATION (not a new velocity),
drones turn smoothly, the way a real vehicle with real motors does.
"""

import math
import numpy as np


# =============================================================================
# 1. SETTINGS  (all the "knobs" in one place; units are metres and seconds)
# =============================================================================

WORLD_SIZE = 100.0        # the arena is a 100 m x 100 m square
N_DRONES = 20             # number of drones in the swarm
DT = 0.1                  # time step: the simulation advances 0.1 s per step

MAX_SPEED = 4.0           # m/s     speed limit of every drone
MAX_FORCE = 2.0           # m/s^2   max size of ONE rule's steering vector
MAX_ACCEL = 4.0           # m/s^2   max size of the TOTAL acceleration (motor limit)

PERCEPTION_RADIUS = 10.0  # m  a drone only "sees" drones closer than this
SEPARATION_RADIUS = 4.0   # m  personal space; closer than this -> push apart
OBSTACLE_RANGE = 8.0      # m  start reacting when this close to an obstacle surface
SLOW_RADIUS = 10.0        # m  start braking when this close to the goal
WALL_MARGIN = 5.0         # m  start turning back when this close to a wall
WAYPOINT_REACHED = 12.0   # m  a drone this close to the waypoint counts as "arrived"
RALLY_FRACTION = 0.9      #    90% of drones arrived -> go to the next waypoint
COLLISION_DISTANCE = 1.0  # m  two drones closer than this count as a collision
OBSTACLE_SLIDE = 1.0      # how strongly drones slide around obstacles (see obstacle_avoidance)
COHESION_GAIN = 0.4       # 1/s^2  spring strength of the cohesion rule

# How important each rule is. The total acceleration is a weighted sum.
# Obstacles get the largest weight because hitting one is the worst outcome.
W_SEPARATION = 2.0
W_ALIGNMENT = 1.0
W_COHESION = 0.8
W_GOAL = 1.0
W_OBSTACLE = 4.0
W_WALL = 2.0

# Safety shield (optional, see shielded_accelerations): rules take over when closer than
SHIELD_OBSTACLE_GAP = 3.0  # m to an obstacle surface
SHIELD_WALL_GAP = 2.0      # m to a wall
SHIELD_NEIGHBOUR_GAP = 1.5 # m to another drone

# How the neural network "sees" the world (see extract_features below)
N_NEIGHBOUR_SLOTS = 5     # the 5 nearest neighbours
GOAL_SENSOR_RANGE = 20.0      # m  inputs are capped at these "sensor ranges"
OBSTACLE_SENSOR_RANGE = 25.0  # m
WALL_SENSOR_RANGE = 10.0      # m
N_OBSTACLE_SLOTS = 2      # the 2 nearest obstacles
N_FEATURES = 2 + 2 + 5 + N_NEIGHBOUR_SLOTS * 5 + N_OBSTACLE_SLOTS * 3 + 4   # = 44


# =============================================================================
# 2. SMALL VECTOR HELPERS
# =============================================================================

def length(v):
    """Length (magnitude) of a 2D vector: Pythagoras, sqrt(x^2 + y^2)."""
    return math.sqrt(v[0] * v[0] + v[1] * v[1])


def unit(v):
    """
    Same direction as v, but length 1 (a "unit vector").
    If v has zero length it has no direction, so we return [0, 0].
    This check is IMPORTANT: dividing by zero would create 'nan' values that
    spread through the whole simulation and make drones vanish.
    """
    L = length(v)
    if L < 1e-9:
        return np.zeros(2)
    return v / L


def limit(v, max_length):
    """Shrink v so its length is at most max_length (direction unchanged)."""
    L = length(v)
    if L > max_length:
        return v * (max_length / L)
    return v


def steer_towards(direction, velocity, strength=1.0):
    """
    Reynolds steering. 'direction' = where I would like to go.
      desired = full speed in that direction
      steer   = desired - current velocity, capped at MAX_FORCE
    'strength' (0..1) lets a rule push gently when the danger is still far away.
    """
    if length(direction) < 1e-9:
        return np.zeros(2)
    desired = MAX_SPEED * unit(direction)
    steer = limit(desired - velocity, MAX_FORCE)
    return steer * strength


# =============================================================================
# 3. NEIGHBOURS
# =============================================================================

def get_neighbours(i, positions):
    """
    Returns a list of (distance, j) for every drone j that drone i can see
    (closer than PERCEPTION_RADIUS), sorted from nearest to farthest.

    Sorting a list of tuples sorts by the first item (the distance), which is
    exactly what we want. Both the rules (all neighbours) and the neural
    network features (the 5 nearest) use this one list, so we compute it once.
    """
    result = []
    xi = positions[i][0]
    yi = positions[i][1]
    for j in range(len(positions)):
        if j == i:
            continue                      # a drone is not its own neighbour
        dx = positions[j][0] - xi
        dy = positions[j][1] - yi
        d = math.sqrt(dx * dx + dy * dy)
        if d < PERCEPTION_RADIUS:
            result.append((d, j))
    result.sort()
    return result


# =============================================================================
# 4. THE FIVE RULES (+ walls)  -  each returns a steering vector (an acceleration)
# =============================================================================

def separation(i, positions, velocities, neighbours):
    """
    RULE 1: don't crash into your neighbours.
    For every drone inside my personal space, add a push pointing AWAY from it.
    The push is 0 at the edge of my personal space and grows quickly as the
    other drone gets closer:
        push += unit(me - them) * (SEPARATION_RADIUS - d) / d
    (at d = 3 m: 0.33,  d = 2 m: 1,  d = 1 m: 3  -> then capped at 1)
    A SMOOTH rule (strength grows gradually) instead of an on/off rule matters
    a lot for the neural network later: smooth functions are much easier to learn.
    """
    push = np.zeros(2)
    for pair in neighbours:
        d = pair[0]
        j = pair[1]
        if d < SEPARATION_RADIUS and d > 1e-6:
            away = unit(positions[i] - positions[j])
            push = push + away * (SEPARATION_RADIUS - d) / d
    return MAX_FORCE * limit(push, 1.0)


def alignment(i, positions, velocities, neighbours):
    """
    RULE 2: fly the same way (and speed) as your friends.
    Steering = (average velocity of neighbours) - (my velocity).
    If I already match them, the correction is zero.
    """
    if len(neighbours) == 0:
        return np.zeros(2)
    total = np.zeros(2)
    for pair in neighbours:
        total = total + velocities[pair[1]]
    average_velocity = total / len(neighbours)
    return limit(average_velocity - velocities[i], MAX_FORCE)


def cohesion(i, positions, velocities, neighbours):
    """
    RULE 3: don't drift away from the group.
    Like a spring attached to the centre of my neighbours: the further away
    the centre is, the harder the pull.   steer = COHESION_GAIN * (centre - me)
    (An earlier version pulled at FULL strength even when the centre was only
    0.5 m away, so the pull direction flipped around randomly. Drones jittered,
    and the neural network could not learn it. Springs are smooth.)
    """
    if len(neighbours) == 0:
        return np.zeros(2)
    total = np.zeros(2)
    for pair in neighbours:
        total = total + positions[pair[1]]
    centre = total / len(neighbours)
    return limit(COHESION_GAIN * (centre - positions[i]), MAX_FORCE)


def goal_seeking(i, positions, velocities, goal):
    """
    RULE 4: head for the target, but BRAKE when close ("arrival" behaviour).
    Far away: desired speed = MAX_SPEED.
    Inside SLOW_RADIUS: desired speed shrinks in proportion to the distance,
    so the drone slows down smoothly instead of overshooting and orbiting.
    """
    to_goal = goal - positions[i]
    d = length(to_goal)
    if d < 1e-6:
        desired = np.zeros(2)
    else:
        speed = MAX_SPEED * min(1.0, d / SLOW_RADIUS)
        desired = speed * unit(to_goal)
    return limit(desired - velocities[i], MAX_FORCE)


def obstacle_avoidance(i, positions, velocities, obstacles, goal):
    """
    RULE 5: steer around circular obstacles.
    For each obstacle (cx, cy, radius):
      gap = distance from me to the obstacle's SURFACE
      if gap < OBSTACLE_RANGE: push away, harder the closer I am
          strength = 0 at the edge of the danger zone, 1 at the surface.

    We also add a SIDEWAYS push ("slide") so the drone goes AROUND the obstacle.
    Without it, a drone flying straight at the centre of a circle is pushed
    straight back while the goal pulls it straight forward: the forces cancel
    and it freezes ("local minimum").

    Which way to slide? Towards the side where the GOAL is:
        side = clip(3 * (sideways_direction . goal_direction) + 0.3,  -1, 1)
    The dot product (.) measures how much the goal lies to the anticlockwise
    side: +1 = fully that way, -1 = fully the other way. The small +0.3 bias
    means there is no point where the slide is zero while the goal is exactly
    behind the obstacle, so drones can never get stuck dead-centre.

    History (each version was tested on 20 worlds):
      v1 "slide towards the side you're already moving to": flipped left/right
         instantly, so the neural network couldn't learn it;
      v2 "slide in proportion to sideways speed": smooth, but zero push when
         flying dead-centre, so groups got stuck behind obstacles;
      v3 "always anticlockwise (roundabout)": never stuck, but half the drones
         went the long way round, splitting the swarm.  (waypoints 36 -> 26)
      v4 this one: smooth, never stuck, takes the short way.
    """
    v = velocities[i]
    goal_direction = unit(goal - positions[i])
    direction = np.zeros(2)
    strongest = 0.0
    for obstacle in obstacles:
        centre = np.array([obstacle[0], obstacle[1]])
        radius = obstacle[2]
        away = positions[i] - centre
        gap = length(away) - radius
        if gap < OBSTACLE_RANGE:
            strength = (OBSTACLE_RANGE - gap) / OBSTACLE_RANGE
            away_dir = unit(away)
            # rotate away_dir by +90 degrees = the anticlockwise direction around the centre
            anticlockwise = np.array([-away_dir[1], away_dir[0]])
            goal_side = anticlockwise[0] * goal_direction[0] + anticlockwise[1] * goal_direction[1]
            side = min(1.0, max(-1.0, 3.0 * goal_side + 0.3))
            slide = anticlockwise * side * OBSTACLE_SLIDE
            direction = direction + (away_dir + slide) * strength
            if strength > strongest:
                strongest = strength
    if strongest == 0.0:
        return np.zeros(2)
    return steer_towards(direction, v, min(1.0, strongest))


def wall_avoidance(i, positions, velocities):
    """
    Extra rule: soft walls. Near an edge, push back towards the middle.
    (We chose soft walls instead of "wrap-around" because wrap-around would
    make the vector-to-goal jump suddenly, which confuses both rules and ML.)
    """
    x = positions[i][0]
    y = positions[i][1]
    direction = np.zeros(2)
    if x < WALL_MARGIN:
        direction[0] += (WALL_MARGIN - x) / WALL_MARGIN
    if x > WORLD_SIZE - WALL_MARGIN:
        direction[0] -= (x - (WORLD_SIZE - WALL_MARGIN)) / WALL_MARGIN
    if y < WALL_MARGIN:
        direction[1] += (WALL_MARGIN - y) / WALL_MARGIN
    if y > WORLD_SIZE - WALL_MARGIN:
        direction[1] -= (y - (WORLD_SIZE - WALL_MARGIN)) / WALL_MARGIN
    strength = min(1.0, length(direction))
    return steer_towards(direction, velocities[i], strength)


def rule_acceleration(i, positions, velocities, goal, obstacles, neighbours):
    """
    THE "TEACHER". Combines all rules into ONE acceleration for drone i.
    This is the function the neural network will try to imitate:

        a = limit( 2.0*sep + 1.0*ali + 0.8*coh + 1.0*goal + 4.0*obs + 2.0*wall ,  MAX_ACCEL )

    A weighted sum: each rule "votes", and the weight says how loud its vote is.
    Obstacles shout the loudest because hitting one is the worst outcome.
    The final limit is the motor: it can only produce MAX_ACCEL in total.

    (Design note: we also tried Reynolds' "priority budget" version, where
    safety rules use up the acceleration budget first. It flew well, but the
    result jumped around so much that the neural network could not learn it
    (test R^2 about 0.3). The smooth weighted sum flies just as safely and is
    far easier to imitate. Choosing a teacher that CAN be imitated matters.)
    """
    a = (W_SEPARATION * separation(i, positions, velocities, neighbours)
         + W_ALIGNMENT * alignment(i, positions, velocities, neighbours)
         + W_COHESION * cohesion(i, positions, velocities, neighbours)
         + W_GOAL * goal_seeking(i, positions, velocities, goal)
         + W_OBSTACLE * obstacle_avoidance(i, positions, velocities, obstacles, goal)
         + W_WALL * wall_avoidance(i, positions, velocities))
    return limit(a, MAX_ACCEL)


# =============================================================================
# 5. PHYSICS: moving every drone one time step forward
# =============================================================================

def move_drones(positions, velocities, accelerations):
    """
    Semi-implicit Euler integration (first-year physics, done in small steps):
        v_new = v + a * dt            (acceleration changes velocity)
        p_new = p + v_new * dt        (velocity changes position)
    Using the NEW velocity for the position is slightly more stable than the old.

    IMPORTANT: this function receives the accelerations of ALL drones, already
    computed. We never compute drone 2's rules after drone 1 has moved,
    otherwise drones would react to a mix of "now" and "the future".
    Returns NEW lists (the old ones are not changed).
    """
    new_positions = []
    new_velocities = []
    for i in range(len(positions)):
        v = limit(velocities[i] + accelerations[i] * DT, MAX_SPEED)
        p = positions[i] + v * DT
        # hard safety clamp so nothing ever leaves the arena
        p[0] = min(max(p[0], 0.0), WORLD_SIZE)
        p[1] = min(max(p[1], 0.0), WORLD_SIZE)
        new_positions.append(p)
        new_velocities.append(v)
    return new_positions, new_velocities


def all_rule_accelerations(positions, velocities, goal, obstacles):
    """Step 1 of every time step: compute the rule acceleration of EVERY drone."""
    accelerations = []
    for i in range(len(positions)):
        neighbours = get_neighbours(i, positions)
        accelerations.append(rule_acceleration(i, positions, velocities,
                                               goal, obstacles, neighbours))
    return accelerations


# =============================================================================
# 6. CREATING A RANDOM WORLD AND SWARM
# =============================================================================

def make_world(rng):
    """
    Builds a random world:
      waypoints : 4 patrol points near the corners, visited in a "bow-tie" order
                  so the swarm crosses the middle (where the obstacles are)
      obstacles : 4 circles (cx, cy, radius) in the middle of the arena,
                  placed so they don't overlap each other or the waypoints
    'rng' is a NumPy random generator; the same seed always gives the same world,
    which lets us compare rules vs AI in EXACTLY the same situation.
    """
    corners = [(15, 15), (85, 85), (85, 15), (15, 85)]
    start = int(rng.integers(0, 4))
    waypoints = []
    for k in range(4):
        cx, cy = corners[(start + k) % 4]
        jitter = rng.uniform(-6, 6, size=2)
        waypoints.append(np.array([cx + jitter[0], cy + jitter[1]]))

    obstacles = []
    attempts = 0
    while len(obstacles) < 4 and attempts < 1000:
        attempts += 1
        cx = rng.uniform(28, 72)
        cy = rng.uniform(28, 72)
        r = rng.uniform(4, 8)
        ok = True
        for other in obstacles:
            d = math.sqrt((cx - other[0]) ** 2 + (cy - other[1]) ** 2)
            if d < r + other[2] + 8:     # leave a gap so the swarm can pass between
                ok = False
        for w in waypoints:
            if math.sqrt((cx - w[0]) ** 2 + (cy - w[1]) ** 2) < r + 10:
                ok = False
        if ok:
            obstacles.append((cx, cy, r))
    return waypoints, obstacles


def make_swarm(rng, centre, spread=8.0):
    """N_DRONES drones scattered within 'spread' m of 'centre', with small random velocities."""
    positions = []
    velocities = []
    for i in range(N_DRONES):
        offset = rng.uniform(-spread, spread, size=2)
        p = centre + offset
        p[0] = min(max(p[0], 3.0), WORLD_SIZE - 3.0)
        p[1] = min(max(p[1], 3.0), WORLD_SIZE - 3.0)
        positions.append(p)
        velocities.append(rng.uniform(-1, 1, size=2))
    return positions, velocities


def swarm_centre(positions):
    total = np.zeros(2)
    for p in positions:
        total = total + p
    return total / len(positions)


def update_waypoint(index, positions, waypoints):
    """
    RALLY POINT LOGIC: move on to the next waypoint only when at least
    RALLY_FRACTION (90% = 18 of 20) of the drones are within WAYPOINT_REACHED
    of the current one.

    Why not just "when the swarm's centre arrives"? Each drone only sees 10 m.
    If an obstacle splits off a straggler and the swarm then turns for the next
    waypoint, nothing pulls the straggler back: it stays lost. Waiting at each
    waypoint lets stragglers catch up, so the swarm re-forms at every rally point.
    (Tested on 20 worlds: this removed most "lost drone" time.)
    Returns (new_index, reached_this_step).
    """
    arrived = 0
    for p in positions:
        if length(p - waypoints[index]) < WAYPOINT_REACHED:
            arrived += 1
    if arrived >= RALLY_FRACTION * len(positions):
        return (index + 1) % len(waypoints), True
    return index, False


# =============================================================================
# 7. WHAT THE NEURAL NETWORK SEES: a fixed-size list of 44 numbers per drone
# =============================================================================
# A neural network needs the SAME number of inputs every time, but a drone can
# have 0 or 19 neighbours. So we describe each drone's situation from its OWN
# point of view ("ego-centric"), with fixed slots:
#
#   own velocity                       2 numbers
#   vector to goal (capped at 20 m)   2
#   neighbour summary                  5  (count/10, avg rel. position 2, avg rel. velocity 2)
#   5 nearest neighbours x 5 numbers  25  (rel. position 2, rel. velocity 2, present-flag 1)
#   2 nearest obstacles  x 3 numbers   6  (rel. centre 2 (capped at 25 m), radius 1)
#   distance to the 4 walls            4  (capped at 10 m)
#                                    ----
#                                     44
#
# The "present-flag" matters: an empty slot is filled with zeros, and without
# the flag "zeros" would look like a drone sitting exactly on top of me!
#
# Why the "neighbour summary"? The alignment and cohesion rules average over
# ALL visible neighbours (often 15+), but the 5 slots only show the nearest 5.
# In our first test WITHOUT the summary, the network could not learn well
# (R^2 was below 0.5) because the information it needed simply wasn't in its
# inputs. Lesson: no model can learn what its inputs don't contain.
# The summary is still a raw observation (averages of what the drone sees),
# NOT the rules' answers, so the network must still learn the rules itself.

FEATURE_NAMES = ["vx", "vy", "goal_dx", "goal_dy",
                 "n_count", "n_avg_dx", "n_avg_dy", "n_avg_dvx", "n_avg_dvy"]
for _k in range(N_NEIGHBOUR_SLOTS):
    FEATURE_NAMES += ["n%d_dx" % _k, "n%d_dy" % _k, "n%d_dvx" % _k,
                      "n%d_dvy" % _k, "n%d_present" % _k]
for _k in range(N_OBSTACLE_SLOTS):
    FEATURE_NAMES += ["obs%d_dx" % _k, "obs%d_dy" % _k, "obs%d_r" % _k]
FEATURE_NAMES += ["wall_left", "wall_right", "wall_bottom", "wall_top"]


def extract_features(i, positions, velocities, goal, obstacles, neighbours):
    p = positions[i]
    v = velocities[i]
    # SENSOR RANGE: the goal vector is capped at 20 m and wall distances at
    # 10 m. Far-away details don't change what a drone should do right now
    # (the goal rule only cares about the direction once it is > 10 m away),
    # and leaving them uncapped let the network MEMORISE each training world
    # ("the goal is 73 m away") instead of learning the rules. Capping them
    # raised the test score a lot. Real drones have limited sensor range too.
    to_goal = limit(goal - p, GOAL_SENSOR_RANGE)
    f = [v[0], v[1], to_goal[0], to_goal[1]]

    # neighbour summary: how many, and their average relative position/velocity
    sum_dp = np.zeros(2)
    sum_dv = np.zeros(2)
    for pair in neighbours:
        j = pair[1]
        sum_dp = sum_dp + (positions[j] - p)
        sum_dv = sum_dv + (velocities[j] - v)
    count = len(neighbours)
    if count > 0:
        sum_dp = sum_dp / count
        sum_dv = sum_dv / count
    f += [count / 10.0, sum_dp[0], sum_dp[1], sum_dv[0], sum_dv[1]]

    for k in range(N_NEIGHBOUR_SLOTS):
        if k < len(neighbours):
            j = neighbours[k][1]
            f += [positions[j][0] - p[0], positions[j][1] - p[1],
                  velocities[j][0] - v[0], velocities[j][1] - v[1], 1.0]
        else:
            f += [0.0, 0.0, 0.0, 0.0, 0.0]      # empty slot, flag = 0

    # sort obstacles by distance to their surface, keep the nearest two
    by_gap = []
    for obstacle in obstacles:
        gap = math.sqrt((obstacle[0] - p[0]) ** 2 + (obstacle[1] - p[1]) ** 2) - obstacle[2]
        by_gap.append((gap, obstacle))
    by_gap.sort()        # tuples sort by their first item: the gap
    for k in range(N_OBSTACLE_SLOTS):
        obstacle = by_gap[k][1]
        rel = limit(np.array([obstacle[0] - p[0], obstacle[1] - p[1]]), OBSTACLE_SENSOR_RANGE)
        f += [rel[0], rel[1], obstacle[2]]

    f += [min(p[0], WALL_SENSOR_RANGE), min(WORLD_SIZE - p[0], WALL_SENSOR_RANGE),
          min(p[1], WALL_SENSOR_RANGE), min(WORLD_SIZE - p[1], WALL_SENSOR_RANGE)]
    return np.array(f)


def all_features(positions, velocities, goal, obstacles):
    """Features of every drone as one table: shape (N_DRONES, 44)."""
    rows = []
    for i in range(len(positions)):
        neighbours = get_neighbours(i, positions)
        rows.append(extract_features(i, positions, velocities, goal, obstacles, neighbours))
    return np.array(rows)


def network_accelerations(model, positions, velocities, goal, obstacles):
    """
    The neural network flies: ONE model.predict call for all 20 drones at once
    (20 separate calls would be about 20x slower). Its outputs are capped by the
    same motor limit as the rules, so the AI can't "cheat" with super-thrust.
    """
    X = all_features(positions, velocities, goal, obstacles)
    predictions = model.predict(X)
    accelerations = []
    for i in range(len(positions)):
        accelerations.append(limit(predictions[i], MAX_ACCEL))
    return accelerations


def shielded_accelerations(model, positions, velocities, goal, obstacles):
    """
    SAFETY SHIELD ("runtime assurance" / "Simplex architecture").
    The neural network flies, but a simple, trusted monitor watches every drone.
    If a drone is in DANGER, the hand-written rules take over for that drone,
    for that moment only. Danger means any of:
      - closer than SHIELD_OBSTACLE_GAP to an obstacle's surface
      - closer than SHIELD_WALL_GAP to a wall
      - closer than SHIELD_NEIGHBOUR_GAP to another drone
      - no neighbours at all (lost: the rules know how to fly alone to the goal)
    Real autonomous aircraft use this idea: a clever but unproven controller,
    backed by a simple, verified one. Returns (accelerations, number_of_takeovers).
    """
    accelerations = network_accelerations(model, positions, velocities, goal, obstacles)
    takeovers = 0
    for i in range(len(positions)):
        p = positions[i]
        neighbours = get_neighbours(i, positions)
        danger = len(neighbours) == 0
        if len(neighbours) > 0 and neighbours[0][0] < SHIELD_NEIGHBOUR_GAP:
            danger = True
        if min(p[0], p[1], WORLD_SIZE - p[0], WORLD_SIZE - p[1]) < SHIELD_WALL_GAP:
            danger = True
        for obstacle in obstacles:
            gap = math.sqrt((p[0] - obstacle[0]) ** 2 + (p[1] - obstacle[1]) ** 2) - obstacle[2]
            if gap < SHIELD_OBSTACLE_GAP:
                danger = True
        if danger:
            accelerations[i] = rule_acceleration(i, positions, velocities, goal, obstacles, neighbours)
            takeovers += 1
    return accelerations, takeovers


# =============================================================================
# 8. MEASURING HOW WELL A SWARM FLIES
# =============================================================================

def swarm_metrics(positions, velocities, obstacles):
    """
    Returns a dict:
      min_distance : closest pair of drones (m)
      collisions   : pairs closer than COLLISION_DISTANCE
      obstacle_hits: drones inside an obstacle
      polarisation : |average heading|, 0 = everyone flies different ways, 1 = all the same
    """
    min_d = 1e9
    collisions = 0
    n = len(positions)
    for i in range(n):
        for j in range(i + 1, n):          # each pair once
            d = length(positions[i] - positions[j])
            if d < min_d:
                min_d = d
            if d < COLLISION_DISTANCE:
                collisions += 1
    hits = 0
    for p in positions:
        for obstacle in obstacles:
            if math.sqrt((p[0] - obstacle[0]) ** 2 + (p[1] - obstacle[1]) ** 2) < obstacle[2]:
                hits += 1
    heading_sum = np.zeros(2)
    for v in velocities:
        heading_sum = heading_sum + unit(v)
    return {"min_distance": min_d, "collisions": collisions,
            "obstacle_hits": hits, "polarisation": length(heading_sum) / n}
