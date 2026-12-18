import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import os

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Config
MANEUVER = "circle"     # "weave", "circle", "straight", "zigzag"
TAU = 0.5              # master - follower delay, seconds

# Guidance gains (PID)
KP_X, KD_X, KI_X = 0.8, 1.2, 0.15   
KP_Z, KD_Z, KI_Z = 0.8, 1.2, 0.15 
INTEGRAL_LIMIT_X = 5.0
INTEGRAL_LIMIT_Z = 5.0

T_FINAL = 25.0         
DT = 0.02              
SAVE_GIF = True
GIF_FPS = 20
GIF_STRIDE = 4        
GIF_DPI = 90          
m = 1.5
g = 9.81
W = m * g
rho = 1.225
S = 0.427
C_D = 1.0

# Constraints 
T_max = 2.0 * W                
T_min = 0.0
theta_max = np.deg2rad(60)     

# Dynamics 
def drag(u, w):
    Du = 0.5 * rho * S * C_D * u * abs(u)
    Dw = 0.5 * rho * S * C_D * w * abs(w)
    return Du, Dw

def dynamics(state, T, theta):
    x, z, u, w = state
    Du, Dw = drag(u, w)
    xdot = u
    zdot = w
    udot = (T * np.sin(theta) - Du) / m
    wdot = (T * np.cos(theta) - W - Dw) / m
    return np.array([xdot, zdot, udot, wdot])

def rk4_step(state, T, theta, dt):
    k1 = dynamics(state, T, theta)
    k2 = dynamics(state + 0.5 * dt * k1, T, theta)
    k3 = dynamics(state + 0.5 * dt * k2, T, theta)
    k4 = dynamics(state + dt * k3, T, theta)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

def master_state(t, maneuver=MANEUVER):
    if maneuver == "straight":
        u_cruise = 3.0
        return np.array([u_cruise * t, 5.0, u_cruise, 0.0])

    if maneuver == "circle":
        R, omega = 8.0, 0.25
        x = R * np.sin(omega * t)
        z = 8 + R * (1 - np.cos(omega * t)) * 0.4
        u = R * omega * np.cos(omega * t)
        w = R * omega * np.sin(omega * t) * 0.4
        return np.array([x, z, u, w])

    if maneuver == "zigzag":
        u_cruise = 2.5
        x = u_cruise * t
        z = 8 + 3 * np.sign(np.sin(0.4 * t)) * min(1, abs(np.sin(0.4 * t)) * 3)
        return np.array([x, z, u_cruise, 0.0])

    u_cruise = 3.0
    climb_rate = 0.3
    x = u_cruise * t
    z = 5.0 + climb_rate * t + 1.0 * np.sin(0.3 * t)
    u = u_cruise
    w = climb_rate + 0.3 * np.cos(0.3 * t)
    return np.array([x, z, u, w])

def guidance_law(follower_state, master_state_delayed, integral_err):
 
    xF, zF, uF, wF = follower_state
    xM, zM, uM, wM = master_state_delayed

    ex, ez = xM - xF, zM - zF
    eu, ew = uM - uF, wM - wF
    ix, iz = integral_err

    ax_des = KP_X * ex + KD_X * eu + KI_X * ix
    az_des = KP_Z * ez + KD_Z * ew + KI_Z * iz

    Du, Dw = drag(uF, wF)
    Fx_req = m * ax_des + Du
    Fz_req = m * az_des + W + Dw

    T = np.hypot(Fx_req, Fz_req)
    theta = np.arctan2(Fx_req, Fz_req)

    # Saturation
    T = np.clip(T, T_min, T_max)
    theta = np.clip(theta, -theta_max, theta_max)
    return T, theta, ex, ez

class DelayBuffer:
    def __init__(self):
        self.times = []
        self.states = []

    def push(self, t, state):
        self.times.append(t)
        self.states.append(state)

    def get_delayed(self, t, tau):
        t_query = t - tau
        if t_query <= self.times[0]:
            return self.states[0]
        times = np.array(self.times)
        idx = np.searchsorted(times, t_query) - 1
        idx = np.clip(idx, 0, len(times) - 2)
        t0, t1 = times[idx], times[idx + 1]
        s0, s1 = self.states[idx], self.states[idx + 1]
        if t1 == t0:
            return s0
        frac = (t_query - t0) / (t1 - t0)
        return s0 + frac * (s1 - s0)

def run_full_sim():
    n_steps = int(T_FINAL / DT)
    t_arr = np.linspace(0, T_FINAL, n_steps)

    follower = np.array([-5.0, 2.0, 0.0, 0.0])
    buffer = DelayBuffer()
    integral_err = np.array([0.0, 0.0])

    xF_log, zF_log = [], []
    xM_log, zM_log = [], []
    T_log, theta_log, sep_log, t_log = [], [], [], []
    ix_log, iz_log = [], []

    for t in t_arr:
        mstate = master_state(t)
        buffer.push(t, mstate)
        mstate_delayed = buffer.get_delayed(t, TAU)

        T, theta, ex, ez = guidance_law(follower, mstate_delayed, integral_err)
        follower = rk4_step(follower, T, theta, DT)

        integral_err = integral_err + np.array([ex, ez]) * DT
        integral_err[0] = np.clip(integral_err[0], -INTEGRAL_LIMIT_X, INTEGRAL_LIMIT_X)
        integral_err[1] = np.clip(integral_err[1], -INTEGRAL_LIMIT_Z, INTEGRAL_LIMIT_Z)

        sep = np.hypot(mstate[0] - follower[0], mstate[1] - follower[1])

        xF_log.append(follower[0]); zF_log.append(follower[1])
        xM_log.append(mstate[0]);  zM_log.append(mstate[1])
        T_log.append(T); theta_log.append(theta); sep_log.append(sep)
        ix_log.append(integral_err[0]); iz_log.append(integral_err[1])
        t_log.append(t)

    return {
        "t": np.array(t_log),
        "xF": np.array(xF_log), "zF": np.array(zF_log),
        "xM": np.array(xM_log), "zM": np.array(zM_log),
        "T": np.array(T_log), "theta": np.array(theta_log),
        "sep": np.array(sep_log),
        "ix": np.array(ix_log), "iz": np.array(iz_log),
    }

def make_drone_marker(ax, color, size=0.6):
    body, = ax.plot([], [], "-", color=color, linewidth=2, zorder=5)
    rotor_l = Circle((0, 0), size * 0.28, facecolor=color, edgecolor=color, alpha=0.35, zorder=5)
    rotor_r = Circle((0, 0), size * 0.28, facecolor=color, edgecolor=color, alpha=0.35, zorder=5)
    ax.add_patch(rotor_l)
    ax.add_patch(rotor_r)
    core, = ax.plot([], [], "o", color=color, markersize=6, zorder=6)
    return body, rotor_l, rotor_r, core

def update_drone_marker(parts, x, z, theta, size=0.6):
    body, rotor_l, rotor_r, core = parts
    # simple visual tilt cue (damped so it doesn't look jittery)
    ang = -theta * 0.5
    dx, dz = np.cos(ang) * size, np.sin(ang) * size
    xl, zl = x - dx, z - dz
    xr, zr = x + dx, z + dz
    body.set_data([xl, xr], [zl, zr])
    rotor_l.center = (xl, zl)
    rotor_r.center = (xr, zr)
    core.set_data([x], [z])

def animate():
    data = run_full_sim()
    n = len(data["t"])
    frame_idx = np.arange(0, n, GIF_STRIDE)

    fig, ax = plt.subplots(figsize=(7, 4.3))
    fig.patch.set_facecolor("#0b0f14")
    ax.set_facecolor("#11161d")
    ax.tick_params(colors="#7c8b99")
    for spine in ax.spines.values():
        spine.set_color("#1c2530")
    ax.grid(True, color="#1c2530", linewidth=0.8)
    ax.set_xlabel("x (m)", color="#dce6ee")
    ax.set_ylabel("z (m)", color="#dce6ee")
    ax.set_title("Master vs Follower - live pursuit (PID guidance)", color="#dce6ee")

    x_all = np.concatenate([data["xM"], data["xF"]])
    z_all = np.concatenate([data["zM"], data["zF"]])
    pad_x = 0.08 * (x_all.max() - x_all.min() + 1e-6) + 2
    pad_z = 0.15 * (z_all.max() - z_all.min() + 1e-6) + 2

    master_trail, = ax.plot([], [], color="#f5a623", linewidth=2, alpha=0.6, label="Master")
    follower_trail, = ax.plot([], [], color="#3ed6c4", linewidth=2, alpha=0.6, label="Follower")
    sep_line, = ax.plot([], [], "--", color="#7c8b99", alpha=0.5, linewidth=1)

    master_parts = make_drone_marker(ax, "#f5a623")
    follower_parts = make_drone_marker(ax, "#3ed6c4")

    txt = ax.text(0.02, 0.96, "", transform=ax.transAxes, color="#dce6ee", fontsize=10, family="monospace", va="top")

    ax.legend(loc="lower right", facecolor="#11161d", edgecolor="#1c2530", labelcolor="#dce6ee")

    TRAIL_LEN = 150  

    def init():
        ax.set_xlim(x_all.min() - pad_x, x_all.max() + pad_x)
        ax.set_ylim(z_all.min() - pad_z, z_all.max() + pad_z)
        return []

    def update(frame_i):
        i = frame_idx[frame_i]
        lo = max(0, i - TRAIL_LEN)

        master_trail.set_data(data["xM"][lo:i+1], data["zM"][lo:i+1])
        follower_trail.set_data(data["xF"][lo:i+1], data["zF"][lo:i+1])
        sep_line.set_data([data["xM"][i], data["xF"][i]], [data["zM"][i], data["zF"][i]])

        update_drone_marker(master_parts, data["xM"][i], data["zM"][i], 0.0)
        update_drone_marker(follower_parts, data["xF"][i], data["zF"][i], data["theta"][i])

        txt.set_text(
            f"t = {data['t'][i]:5.1f} s\n"
            f"separation = {data['sep'][i]:5.2f} m\n"
            f"T = {data['T'][i]:5.2f} N  (T_max={T_max:.2f})\n"
            f"theta = {np.rad2deg(data['theta'][i]):5.1f} deg  (max={np.rad2deg(theta_max):.0f})\n"
            f"Ix,Iz = {data['ix'][i]:5.2f}, {data['iz'][i]:5.2f}"
        )

        cx = 0.5 * (data["xM"][i] + data["xF"][i])
        cz = 0.5 * (data["zM"][i] + data["zF"][i])
        half_w = max(10, pad_x)
        half_h = max(6, pad_z)
        ax.set_xlim(cx - half_w, cx + half_w)
        ax.set_ylim(cz - half_h, cz + half_h)
        return []

    ani = animation.FuncAnimation(
        fig, update, frames=len(frame_idx), init_func=init,
        interval=1000 / GIF_FPS, blit=False
    )

    if SAVE_GIF:
        gif_path = os.path.join(OUT_DIR, "drone_follow.gif")
        print(f"Rendering GIF to {gif_path} ... (this takes a bit)")
        writer = animation.PillowWriter(fps=GIF_FPS)
        ani.save(gif_path, writer=writer, dpi=GIF_DPI)
        print("GIF saved.")

    try:
        plt.show()
    except Exception:
        pass
    return data

if __name__ == "__main__":
    animate()