# DamperRL

**Can reinforcement learning damp a cart with only an onboard motor?** Mount an eccentric mass on a spring-mounted cart and use motor torque to make the mass push back on the cart. Train a policy in simulation to time that reaction and drain energy from the oscillation.

![The cart with the motor off and with the REINFORCE policy, from the same start](damping.gif)

The torque comes from a small neural network (5 inputs -> 32 ReLU -> mean and log std of a Gaussian) trained with REINFORCE in plain NumPy. With a **±5 N·m** torque limit, the policies of all three seeds cut RMS cart displacement by **72–73%** versus zero torque, on 33 starts not used in training, and improve every one of them.

## Run

With NumPy and Matplotlib installed:

```sh
python training.py        # train seeds 0, 1, 2 (~3 min each), saves policy_best_seed*.npz
python training.py demo   # compare them with zero torque, animation to damping.gif (trains first if needed)
python viz.py             # animation of the cart and pendulum
```

## Training

REINFORCE in plain NumPy, down to the handwritten backward pass. [`env.py`](env.py) steps a batch of carts together and holds the policy and discounted return code. [`training.py`](training.py) runs the rollouts, updates the policy, and makes the demo.

**The score.** Charge the policy for cart motion and give it a small bill for torque. The reward per second is $-(\dot{x}^2 + \omega^2 x^2) - c\,N^2$. The first term is the negative cart vibration energy divided by $(M+m)/2$, with $\omega^2=K/(M+m)$. Keeping both position and velocity in the score means a cart at the far end of its swing still pays for that displacement.

**The batch.** Draw 8 starts ($|x_0| \le 0.2$ m, $|\theta_0| \le 0.3$ rad) and run 4 copies of each for 20 s with independent exploration noise. That's 32 episodes per update. At each step, score each rollout against the mean return of its three siblings from the same start. Divide those advantages by their standard deviation and take an SGD step with learning rate 1. The policy picks torque every 10 ms, with $\gamma=0.99995$ per decision.

**The knobs that mattered.**

- **Turn up the cart inputs.** $x$ and $\dot{x}$ are roughly 0.1 in magnitude while the other inputs are closer to 1. `obs_scale` gives both a 10× boost. Without it, the policy was still worse than zero torque after 300 updates.
- **Start with weights of both signs.** The first layer uses zero-mean He initialization. All-positive weights learned once we scaled the inputs, but training was more erratic.
- **Give the policy time to see the next swing.** At 10 ms per action, $\gamma \le 0.98$ makes future rewards fade fast. In those runs the policy hit the torque limit and pumped the oscillation.

## Physics

The system consists of a cart of mass $M$, constrained to move
horizontally and connected to a spring of stiffness $K$.
An eccentric point mass $m$ is mounted on the cart through
a rigid, massless arm of length $e$.

The motor applies a controllable torque $N(t)$ to the eccentric mass.
The equations also allow an external force $F(t)$ on the cart.
Training and the demo set $F(t)=0$ and start the system away from
equilibrium to test how quickly the controller damps free oscillations.
Training and testing under external disturbances is future work.

The system has two degrees of freedom: $x$ (horizontal displacement from equilibrium) and $\theta$ (angular position of the eccentric mass)

### 1. Kinematics

The position of the eccentric mass in the inertial reference
frame is

$$
\begin{aligned}
x_m &= x + e\sin\theta,\quad y_m &= -e\cos\theta.
\end{aligned}
$$

Taking the time derivatives, we obtain the velocity components:

$$
\begin{aligned}
\dot{x}_m &= \dot{x} + e\dot{\theta}\cos\theta,\quad \dot{y}_m &= e\dot{\theta}\sin\theta.
\end{aligned}
$$

### 2. Kinetic Energy

$$
T_M = \frac{1}{2}M\dot{x}^2, \quad T_m = \frac{1}{2}m
\left(\dot{x}_m^2+\dot{y}_m^2\right) = \frac{1}{2}m
\left[
(\dot{x}+e\dot{\theta}\cos\theta)^2
+e^2\dot{\theta}^2\sin^2\theta
\right].
$$

The total kinetic energy becomes

$$
\boxed{
T =
\frac{1}{2}(M+m)\dot{x}^2
+me\dot{x}\dot{\theta}\cos\theta
+\frac{1}{2}me^2\dot{\theta}^2
}
$$

### 3. Potential Energy

It consists of an elastic contribution
from the spring and a gravitational contribution from
the eccentric mass:

$$
V_K = \frac{1}{2}Kx^2, \quad V_g = -mge\cos\theta.
$$

Therefore,

$$
\boxed{
V = \frac{1}{2}Kx^2-mge\cos\theta
}
$$

### 4. Lagrangian

$$
\mathcal{L}=T-V =
\frac{1}{2}(M+m)\dot{x}^2
+me\dot{x}\dot{\theta}\cos\theta
+\frac{1}{2}me^2\dot{\theta}^2
-\frac{1}{2}Kx^2
+mge\cos\theta.
$$

The generalized coordinates and forces are

$$
\mathbf{q} =
\begin{bmatrix}
x\\
\theta
\end{bmatrix},
\qquad
\mathbf{Q} =
\begin{bmatrix}
F(t)\\
N(t)
\end{bmatrix}.
$$

The general equations of motion:

$$
\frac{d}{dt}
\left(\frac{\partial\mathcal{L}}{\partial\dot{q}_i}\right)
-\frac{\partial\mathcal{L}}{\partial q_i}
=Q_i.
$$

### 5. Equations of Motion

#### Translational motion (x)

$$
\frac{\partial\mathcal{L}}{\partial\dot{x}}
=(M+m)\dot{x}+me\dot{\theta}\cos\theta, \quad \frac{d}{dt}
\left(\frac{\partial\mathcal{L}}{\partial\dot{x}}\right)
=(M+m)\ddot{x}
+me\ddot{\theta}\cos\theta
-me\dot{\theta}^2\sin\theta, \quad \frac{\partial\mathcal{L}}{\partial x}=-Kx.
$$

The resulting equation of motion is

$$
\boxed{
(M+m)\ddot{x}
+me\ddot{\theta}\cos\theta
-me\dot{\theta}^2\sin\theta
+Kx=F(t)
}
$$

#### Rotational motion ($\theta$)

$$
\frac{\partial\mathcal{L}}{\partial\dot{\theta}}
=me\dot{x}\cos\theta+me^2\dot{\theta}, \quad \frac{d}{dt}
\left(\frac{\partial\mathcal{L}}{\partial\dot{\theta}}\right)
=me\ddot{x}\cos\theta
-me\dot{x}\dot{\theta}\sin\theta
+me^2\ddot{\theta}, \quad \frac{\partial\mathcal{L}}{\partial\theta}
=-me\dot{x}\dot{\theta}\sin\theta
-mge\sin\theta.
$$

After cancellation, we obtain

$$
\boxed{
me^2\ddot{\theta}
+me\ddot{x}\cos\theta
+mge\sin\theta=N(t)
}
$$

### 6. Coupled Dynamical System

The complete system is described by two coupled, nonlinear, second-order differential equations so they must be solved simultaneously

$$
\begin{bmatrix} M+m & me\cos\theta \\ me\cos\theta & me^2 \end{bmatrix} \begin{bmatrix} \ddot{x} \\ \ddot{\theta} \end{bmatrix} = \begin{bmatrix} F(t)-Kx+me\dot{\theta}^2\sin\theta \\ N(t)-mge\sin\theta \end{bmatrix}.
$$

We can invert the mass matrix and make it explicit on the other side isolating the free coordinates:

$$
\boxed{
\ddot{x}=
\frac{
me^2\left(F(t)-Kx+me\dot{\theta}^2\sin\theta\right)
-me\cos\theta\left(N(t)-mge\sin\theta\right)
}{
(M+m)me^2-(me\cos\theta)^2
}
}
$$

$$
\boxed{
\ddot{\theta}=
\frac{
(M+m)\left(N(t)-mge\sin\theta\right)
-me\cos\theta\left(F(t)-Kx+me\dot{\theta}^2\sin\theta\right)
}{
(M+m)me^2-(me\cos\theta)^2
}
}
$$

For convenience, we introduce the determinant [which is positive for $M,m,e>0$, so the mass matrix is invertible for any angular position, really good for us :) ]

$$
\begin{aligned}
D &= (M+m)me^2-(me\cos\theta)^2,\\
b_1 &= F(t)-Kx+me\dot{\theta}^2\sin\theta,\\
b_2 &= N(t)-mge\sin\theta.
\end{aligned}
$$

So:

$$
\boxed{
\begin{aligned}
\ddot{x} &= \frac{me^2b_1-me\cos\theta\,b_2}{D},\\
\ddot{\theta} &= \frac{(M+m)b_2-me\cos\theta\,b_1}{D}.
\end{aligned}
}
$$
