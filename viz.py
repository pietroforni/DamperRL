import math
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from env import Env

def visualize_env(steps=150, action=0, theta=3.14, x=1.0, F_t=lambda t: 0, n=1):
    sim_env = Env(m= 100, theta=theta, x=x, F_t=F_t, delta_t=0.0001)
    history = []

    for i in range(steps):
        s = sim_env.state
        if i % n == 0:  # keep one frame every n simulation steps
            history.append((s['time'], s['x'], s['theta']))
        Env.integrator(s, action)

    arm_len = sim_env.state['e']
    max_x = max(max(abs(item[1]) + arm_len + 1.0 for item in history), 2.5)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(-max_x, max_x)
    ax.set_ylim(-arm_len - 0.8, 1.2)
    ax.set_aspect('equal')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.set_xlabel('Position x (m)')
    ax.set_ylabel('Vertical height (m)')
    ax.set_title('Cart-Pendulum with Spring Visualization')

    # Track and anchor
    ax.axhline(0, color='black', linewidth=1.5)
    ax.plot(0, 0, marker='s', markersize=8, color='dimgray')

    # Cart rectangle
    cart_w, cart_h = 0.5, 0.25
    cart_patch = patches.Rectangle(
        (-cart_w / 2, -cart_h / 2), cart_w, cart_h,
        linewidth=1.5, edgecolor='navy', facecolor='royalblue'
    )
    ax.add_patch(cart_patch)

    # Spring line (from anchor at x=0 to left edge of cart)
    spring_line, = ax.plot([], [], color='darkgreen', linewidth=2)

    # Pendulum rod and bob
    rod_line, = ax.plot([], [], color='firebrick', linewidth=2.5)
    bob_dot, = ax.plot([], [], marker='o', markersize=12, color='crimson')
    trace_line, = ax.plot([], [], color='crimson', linewidth=1, alpha=0.4)

    time_text = ax.text(0.02, 0.94, '', transform=ax.transAxes)

    bob_x_trace, bob_y_trace = [], []

    def spring_coords(x_end, n_coils=8, y_amp=0.08):
        if abs(x_end) < 1e-6:
            return [0.0], [0.0]
        xs = [0.0]
        ys = [0.0]
        for i in range(1, n_coils * 2):
            frac = i / (n_coils * 2)
            xs.append(frac * x_end)
            ys.append(y_amp if i % 2 == 1 else -y_amp)
        xs.append(x_end)
        ys.append(0.0)
        return xs, ys

    def update(frame_idx):
        t, cart_x, th = history[frame_idx]

        # Update cart
        cart_patch.set_xy((cart_x - cart_w / 2, -cart_h / 2))

        # Update spring to left face of cart
        left_edge = cart_x - cart_w / 2
        sx, sy = spring_coords(left_edge)
        spring_line.set_data(sx, sy)

        # Pendulum bob position: theta = 0 hangs straight down (-y)
        bob_x = cart_x + arm_len * math.sin(th)
        bob_y = -arm_len * math.cos(th)

        rod_line.set_data([cart_x, bob_x], [0.0, bob_y])
        bob_dot.set_data([bob_x], [bob_y])

        bob_x_trace.append(bob_x)
        bob_y_trace.append(bob_y)
        trace_line.set_data(bob_x_trace, bob_y_trace)

        time_text.set_text(f"t = {t:.2f} s | x = {cart_x:.2f} m | θ = {math.degrees(th):.1f}°")
        return cart_patch, spring_line, rod_line, bob_dot, trace_line, time_text

    interval_ms = n * sim_env.state['delta_t'] * 1000
    ani = animation.FuncAnimation(
        fig, update, frames=len(history), interval=interval_ms, blit=True, repeat=True
    )
    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    visualize_env(steps=2000000, n=300)
