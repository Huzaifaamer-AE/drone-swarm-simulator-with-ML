"""
1_run_swarm.py  -  WATCH THE RULE-BASED SWARM FLY
==================================================


What you will see
-----------------
* 20 drones (arrows pointing the way each one flies) with faint trails
* grey circles = obstacles, gold star = the current target (waypoint)
* the swarm patrols 4 waypoints, crossing the middle where the obstacles are
* CLICK anywhere on the map to send the swarm there instead.
  Once it arrives, it goes back to its patrol.
* live numbers at the top: time, closest pair of drones, polarisation, collisions

There is NO artificial intelligence here. Each drone only follows the six
hand-written rules in swarm_core.py and only looks at its nearby neighbours.
The "flock" behaviour you see is EMERGENT: nobody is in charge, and no drone
knows the overall plan.

Settings to play with (edit swarm_core.py, then run again):
  W_COHESION = 0     -> the swarm stops holding together
  W_ALIGNMENT = 0    -> drones stop agreeing on a direction (messier flight)
  W_SEPARATION = 0   -> drones pile on top of each other (watch "collisions")
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

import swarm_core as sc

SEED = 7              # change it to get a different random world
TRAIL_LENGTH = 40     # how many past positions each trail shows
SAVE_GIF = False      # True -> saves figures/rules_swarm.gif instead of showing a window
GIF_FRAMES = 300


# -----------------------------------------------------------------------------
# Simulation state. We keep everything that changes in ONE dictionary, because
# the animation function below needs to read AND change it every frame.
# -----------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
waypoints, obstacles = sc.make_world(rng)
positions, velocities = sc.make_swarm(rng, waypoints[0])

state = {
    "positions": positions,
    "velocities": velocities,
    "waypoint_index": 1,     # drones start at waypoint 0 and fly to waypoint 1
    "custom_goal": None,     # set when you click on the map
    "step": 0,
    "collisions": 0,
    "trails": [],            # trails[i] = list of past (x, y) of drone i
}
for i in range(sc.N_DRONES):
    state["trails"].append([])


def current_goal():
    """A clicked goal has priority over the patrol route."""
    if state["custom_goal"] is not None:
        return state["custom_goal"]
    return waypoints[state["waypoint_index"]]


def simulation_step():
    """One time step: (1) compute ALL accelerations, (2) move ALL drones, (3) bookkeeping."""
    goal = current_goal()
    accelerations = sc.all_rule_accelerations(state["positions"], state["velocities"],
                                              goal, obstacles)
    new_p, new_v = sc.move_drones(state["positions"], state["velocities"], accelerations)
    state["positions"] = new_p
    state["velocities"] = new_v
    state["step"] += 1

    if state["custom_goal"] is not None:
        # clicked goal reached? go back to patrolling
        if sc.length(sc.swarm_centre(new_p) - state["custom_goal"]) < sc.WAYPOINT_REACHED:
            state["custom_goal"] = None
    else:
        index, reached = sc.update_waypoint(state["waypoint_index"], new_p, waypoints)
        state["waypoint_index"] = index

    for i in range(sc.N_DRONES):
        state["trails"][i].append((new_p[i][0], new_p[i][1]))
        if len(state["trails"][i]) > TRAIL_LENGTH:
            state["trails"][i].pop(0)        # forget the oldest point


# -----------------------------------------------------------------------------
# Drawing. We create every drawn object ONCE here, then the animation only
# moves them. Re-creating them every frame would be very slow.
# -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(0, sc.WORLD_SIZE)
ax.set_ylim(0, sc.WORLD_SIZE)
ax.set_aspect("equal")
ax.set_facecolor("#0b1622")            # dark "radar screen" background
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")

for obstacle in obstacles:
    ax.add_patch(plt.Circle((obstacle[0], obstacle[1]), obstacle[2], color="#5b6b7a"))
    # dashed ring = the zone where drones start reacting
    ax.add_patch(plt.Circle((obstacle[0], obstacle[1]), obstacle[2] + sc.OBSTACLE_RANGE,
                            fill=False, linestyle="--", color="#5b6b7a", alpha=0.5))

for w in waypoints:
    ax.plot(w[0], w[1], marker="o", color="#f2c14e", alpha=0.3, markersize=10)

trail_lines = []
for i in range(sc.N_DRONES):
    line, = ax.plot([], [], color="#4fc3f7", alpha=0.35, linewidth=1)
    trail_lines.append(line)

goal_marker, = ax.plot([], [], marker="*", color="#f2c14e", markersize=22)


def arrow_data():
    """quiver needs x, y and an arrow direction (u, v) for every drone."""
    xs, ys, us, vs = [], [], [], []
    for i in range(sc.N_DRONES):
        heading = sc.unit(state["velocities"][i])
        xs.append(state["positions"][i][0])
        ys.append(state["positions"][i][1])
        us.append(heading[0])
        vs.append(heading[1])
    return xs, ys, us, vs


xs, ys, us, vs = arrow_data()
drones = ax.quiver(xs, ys, us, vs, color="#4fc3f7", scale=35, width=0.006,
                   headwidth=4, headlength=5, pivot="middle")
info = ax.set_title("")


def on_click(event):
    """matplotlib calls this function whenever you click. event.xdata/ydata = map coordinates."""
    if event.inaxes == ax and event.xdata is not None:
        state["custom_goal"] = np.array([event.xdata, event.ydata])


fig.canvas.mpl_connect("button_press_event", on_click)


def update(frame):
    """FuncAnimation calls this once per frame: advance the physics, then redraw."""
    simulation_step()

    xs, ys, us, vs = arrow_data()
    drones.set_offsets(np.column_stack([xs, ys]))      # move the arrows
    drones.set_UVC(us, vs)                             # turn the arrows

    for i in range(sc.N_DRONES):
        trail = state["trails"][i]
        trail_lines[i].set_data([pt[0] for pt in trail], [pt[1] for pt in trail])

    goal = current_goal()
    goal_marker.set_data([goal[0]], [goal[1]])

    m = sc.swarm_metrics(state["positions"], state["velocities"], obstacles)
    state["collisions"] += m["collisions"]
    mode = "CLICKED GOAL" if state["custom_goal"] is not None else "patrol"
    info.set_text("t = %5.1f s | closest pair %.1f m | polarisation %.2f | "
                  "collisions %d | %s"
                  % (state["step"] * sc.DT, m["min_distance"], m["polarisation"],
                     state["collisions"], mode))
    return drones, goal_marker, info


# IMPORTANT: keep the animation in a variable ('anim'). If you don't, Python
# deletes it straight away and you get a frozen, empty window.
if SAVE_GIF:
    import os
    os.makedirs("figures", exist_ok=True)
    anim = FuncAnimation(fig, update, frames=GIF_FRAMES, interval=50)
    anim.save("figures/rules_swarm.gif", writer=PillowWriter(fps=20))
    print("Saved figures/rules_swarm.gif")
else:
    anim = FuncAnimation(fig, update, interval=30, cache_frame_data=False)
    print("Close the window to stop. Click on the map to move the target.")
    plt.show()
