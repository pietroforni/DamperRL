import math
import numpy as np

class Env():
    def __init__(self, theta=0, x=0, F_t= lambda t : 0, M=10, m=1, K=10, e=1, g=9.81, delta_t=0.0001, n_envs=None):
        # n_envs=None: one simulation, every state entry is a float (this is what viz.py uses)
        # n_envs=B   : B simulations stepped together, every state entry is an array of shape (B,).
        #              theta and x can be a number (same start for all) or an array with one value per simulation.
        if n_envs is None:
            init = lambda v: float(v)
        else:
            init = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (n_envs,)).copy()
        self.n_envs = n_envs

        self.theta    = init(theta)   #angle pendulum
        self.d_theta  = init(0)
        self.dd_theta = init(0)

        self.x   =      init(x)       #pos cart
        self.d_x =      init(0)
        self.dd_x=      init(0)

        self.F_t =      F_t     #disturbance force (function)
        self.M   =      M       #mass cart
        self.m   =      m       #mass pendulum
        self.K   =      K       #spring stiffness 
        self.e   =      e       #lenght arm pendulum
        self.g   =      g       #gravity

        self.delta_t  = delta_t
        self.time     = 0

        self.state = {
            'theta'     : self.theta, 
            'd_theta'   : self.d_theta,
            'dd_theta'  : self.dd_theta,
            'x'         : self.x,
            'd_x'       : self.d_x,
            'dd_x'      : self.dd_x,
            'F_t'       : self.F_t,
            'M'         : self.M,
            'm'         : self.m,
            'K'         : self.K,
            'e'         : self.e,
            'g'         : self.g,
            'delta_t'   : self.delta_t,
            'time'      : self.time,}

    @staticmethod
    def obs(state):
        """[sin_theta, cos_theta, d_theta, x, d_x]: shape (5,) for one simulation, (B, 5) for B simulations"""
        return np.stack([np.sin(state['theta']), np.cos(state['theta']), state['d_theta'], state['x'], state['d_x']], axis=-1)

    @staticmethod
    def energy(state):
        kinetic = (0.5 * (state['M'] + state['m']) * state['d_x']**2
                   + 0.5 * state['m'] * state['e']**2 * state['d_theta']**2
                   + state['m'] * state['e'] * np.cos(state['theta'])
                   * state['d_x'] * state['d_theta'])
        elastic = 0.5 * state['K'] * state['x']**2
        gravitational = state['m'] * state['g'] * state['e'] * (1 - np.cos(state['theta']))
        return kinetic + elastic + gravitational

    @staticmethod
    def dynamics(state, action):
        # action: one torque, or an array with one torque per simulation
        me              = state['m'] * state['e']
        F_t             = state['F_t'](state['time'])
        N_t             = action
        theta           = state['theta']
        if isinstance(theta, float):   # one simulation: math is several times faster than numpy on plain floats
            cos, sin    = math.cos(theta), math.sin(theta)
        else:
            cos, sin    = np.cos(theta), np.sin(theta)

        D               = (state['M'] + state['m']) * (state['m'] * state['e']**2) - (me * cos)**2
        b_1             = F_t - state['K'] * state['x'] + me * state['d_theta']**2 * sin
        b_2             = N_t - me * state['g'] * sin

        state['dd_x']      = (state['m'] * state['e']**2 * b_1 - me * cos * b_2)/D
        state['dd_theta']  = ((state['M'] + state['m'])*b_2 - me * cos * b_1)/D

        return state

    @staticmethod
    def integrator(state, action): # we assume constant acceleration during delta_t
    
        state = Env.dynamics(state,action)
        
        state['theta']     += state['d_theta']  * state['delta_t'] + 0.5 * state['dd_theta'] * state['delta_t']**2
        state['d_theta']   += state['dd_theta'] * state['delta_t']
        
        state['x']         += state['d_x']  * state['delta_t'] + 0.5 * state['dd_x'] * state['delta_t']**2
        state['d_x']       += state['dd_x'] * state['delta_t']

        state['time']      += state['delta_t']

        return state

    @staticmethod
    def reward(state):
        return - state['d_x']**2 # - state['time'] , it is independent of the action, so it does not affect the policy gradient



class Policy():
    def __init__(self, input_size = 5, output_size = 2, h_size=32):   
        self.W1 = np.random.rand(input_size, h_size)
        self.b1 = np.zeros(h_size)
        self.W2 = 0.01 * np.random.rand(h_size, output_size) # this very small so that mu and log_std are near 0
        self.b2 = np.array([0,-0.7])

        self.lr = 0.03
        self.cache = []     # one entry per action_sampled() call, emptied by update()

        #TODO: check if we want to be able to increase the number of hidden layers 
        # W1 [input_size,h_size]
        #n_hidd_layers x W2 [h_size,h_size]
        #W3 [h_size, output_size]

    def relu(self, x):
        return  x * (x > 0)
    
    def forward(self, obs):
        self.h1 = obs @ self.W1 + self.b1
        self.a1 = self.relu(self.h1)
        self.out = self.a1 @ self.W2 + self.b2
        return self.out

    def action_sampled(self, obs):
        # obs: shape (5,) -> one action, or (B, 5) -> B actions
        out = self.forward(obs)
        self.mu, self.log_std = out[..., 0], out[..., 1]
        self.std = np.exp(self.log_std)
        self.a = self.mu + self.std * np.random.randn(*np.shape(self.mu))
        # self.h1, self.a1, ... are overwritten at every forward pass, so we keep them for backward()
        self.cache.append((obs, self.h1, self.a1, self.mu, self.std, self.a))
        return self.a

    def backward(self, t, G):
        """Gradients of loss = -G * log_prob(action_t | obs_t), using the activations saved at step t.
        The minus sign is there because update() does gradient descent.
        With B simulations, G has one value per simulation and the gradients are SUMMED over them."""
        obs, h1, a1, mu, std, a = self.cache[t]
        z = (a - mu) / std

        # dloss/dout, with out = [mu, log_std]; shape (2,) or (B, 2)
        d_out = -np.asarray(G)[..., None] * np.stack([z / std, z**2 - 1], axis=-1)

        # rows(v): (n,) -> (1, n) and (B, n) -> (B, n), so u^T @ v is the outer product summed over the batch
        rows = lambda v: v.reshape(-1, v.shape[-1])

        # output layer: out = a1 @ W2 + b2
        self.grad_W2 = rows(a1).T @ rows(d_out)
        self.grad_b2 = rows(d_out).sum(0)

        # hidden layer: a1 = relu(h1), h1 = obs @ W1 + b1
        d_h1 = (d_out @ self.W2.T) * (h1 > 0)
        self.grad_W1 = rows(obs).T @ rows(d_h1)
        self.grad_b1 = rows(d_h1).sum(0)

    def update(self, grad_W1, grad_W2, grad_b1, grad_b2):
        self.W1 -= self.lr * grad_W1
        self.W2 -= self.lr * grad_W2
        self.b1 -= self.lr * grad_b1
        self.b2 -= self.lr * grad_b2
        self.cache.clear()      # saved activations belong to the old weights


def discounted_returns(rewards, gamma):
    """g[t] = rewards[t] + gamma * g[t+1], in O(T). rewards: shape (T,) or (T, B), time first."""
    g = np.zeros_like(rewards, dtype=float)
    G = np.zeros_like(rewards[0], dtype=float)
    for t in reversed(range(len(rewards))):
        G = rewards[t] + gamma * G
        g[t] = G
    return g


if __name__ == '__main__':

    len_episode = 20 #seconds
    agent_dt = 0.01
    gamma = 0.99995
    n_envs = 32     # simulations per update, all run with the same policy. Up to ~128 costs about the same time as 8
    policy = Policy()

    for update in range(1000):
        env = Env(x=0.1, n_envs=n_envs)
        state = env.state

        n_agent_steps = round(len_episode/agent_dt)
        substeps = round(agent_dt/env.delta_t)       # physics steps per agent step
        rewards = np.zeros((n_agent_steps, n_envs))  # time first, so rewards[t] lines up with policy.cache[t]

        # n_envs complete episodes, stepped together
        for step in range(n_agent_steps):
            obs = env.obs(state)                     # (n_envs, 5)
            action = policy.action_sampled(obs)      # (n_envs,)

            for _ in range(substeps):
                state = env.integrator(state, action)
                rewards[step] += env.reward(state) * env.delta_t

        g = discounted_returns(rewards, gamma)       # (n_agent_steps, n_envs)

        # Baseline: at each time step, subtract the mean return of the OTHER simulations.
        # It removes what every simulation shares (e.g. early steps always have more cost ahead),
        # and leaving the simulation itself out keeps the gradient unbiased.
        advantages = g - (g.sum(axis=1, keepdims=True) - g) / (n_envs - 1)

        #Update policy
        grads_W1 = 0
        grads_W2 = 0
        grads_b1 = 0
        grads_b2 = 0

        for t in range(n_agent_steps):
            policy.backward(t, advantages[t])        # summed over the n_envs simulations
            grads_W1+=policy.grad_W1
            grads_W2+=policy.grad_W2
            grads_b1+=policy.grad_b1
            grads_b2+=policy.grad_b2

        n_samples = n_agent_steps * n_envs
        policy.update(grads_W1/n_samples, grads_W2/n_samples, grads_b1/n_samples, grads_b2/n_samples)

        print(f"update {update:4d}  mean return {rewards.sum(axis=0).mean():+.4f}", flush=True)



