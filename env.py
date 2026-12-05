import math
import numpy as np

class Env():
    def __init__(self, theta=0, x=0, F_t= lambda t : 0, M=10, m=1, K=10, e=1, g=9.81, delta_t=0.0001):

        self.theta    = theta   #angle pendulum
        self.d_theta  = 0
        self.dd_theta = 0

        self.x   =      x       #pos cart
        self.d_x =      0
        self.dd_x=      0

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
        """return {'sin_theta': math.sin(state['theta']),
                'cos_theta': math.cos(state['theta']),
                'd_theta'  : state['d_theta'], 
                'x'      : state['x'],
                'd_x'    : state['d_x']}"""
        
        return np.array([math.sin(state['theta']), math.cos(state['theta']), state['d_theta'],state['x'],state['d_x']])

    @staticmethod
    def energy(state):
        kinetic = (0.5 * (state['M'] + state['m']) * state['d_x']**2
                   + 0.5 * state['m'] * state['e']**2 * state['d_theta']**2
                   + state['m'] * state['e'] * math.cos(state['theta'])
                   * state['d_x'] * state['d_theta'])
        elastic = 0.5 * state['K'] * state['x']**2
        gravitational = state['m'] * state['g'] * state['e'] * (1 - math.cos(state['theta']))
        return kinetic + elastic + gravitational

    @staticmethod
    def dynamics(state, action):
        me              = state['m'] * state['e']
        F_t             = state['F_t'](state['time'])
        N_t             = action 
        
        D               = (state['M'] + state['m']) * (state['m'] * state['e']**2) - (me * math.cos(state['theta']))**2
        b_1             = F_t - state['K'] * state['x'] + me * state['d_theta']**2 * math.sin(state['theta'])
        b_2             = N_t - me * state['g'] * math.sin(state['theta'])

        state['dd_x']      = (state['m'] * state['e']**2 * b_1 - me * math.cos(state['theta']) * b_2)/D
        state['dd_theta']  = ((state['M'] + state['m'])*b_2 - me * math.cos(state['theta']) * b_1)/D
        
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
        self.mu, self.log_std = self.forward(obs)       
        self.std = np.exp(self.log_std)
        self.a = self.mu + self.std * np.random.randn()
        # self.h1, self.a1, ... are overwritten at every forward pass, so we keep them for backward()
        self.cache.append((obs, self.h1, self.a1, self.mu, self.std, self.a))
        return self.a

    def backward(self, t, G):
        """Gradients of loss = -G * log_prob(action_t | obs_t), using the activations saved at step t.
        The minus sign is there because update() does gradient descent."""
        obs, h1, a1, mu, std, a = self.cache[t]
        z = (a - mu) / std

        # dloss/dout, with out = [mu, log_std]
        d_out = -G * np.array([z / std, z**2 - 1])

        # output layer: out = a1 @ W2 + b2
        self.grad_W2 = np.outer(a1, d_out)
        self.grad_b2 = d_out

        # hidden layer: a1 = relu(h1), h1 = obs @ W1 + b1
        d_h1 = (self.W2 @ d_out) * (h1 > 0)
        self.grad_W1 = np.outer(obs, d_h1)
        self.grad_b1 = d_h1

    def update(self, grad_W1, grad_W2, grad_b1, grad_b2):
        self.W1 -= self.lr * grad_W1
        self.W2 -= self.lr * grad_W2
        self.b1 -= self.lr * grad_b1
        self.b2 -= self.lr * grad_b2
        self.cache.clear()      # saved activations belong to the old weights



if __name__ == '__main__':

    len_episode = 20 #seconds
    agent_dt = 0.01
    gamma = 0.5
    policy = Policy()

    for episode in range(1000):
        env = Env(x=0.1)
        state = env.state

        #episode traj
        observations = []
        actions = []
        rewards = []
        g = []
        G = 0
        n_physics_steps = int(len_episode/env.delta_t)
        n_agent_steps = int(len_episode/agent_dt)

        # This is a complete episode (done with the same policy)
        for step in range(n_agent_steps):
            obs = env.obs(state)
            action = policy.action_sampled(obs)

            rew = 0.0
            for _ in range(int(n_physics_steps/n_agent_steps)):
                state = env.integrator(state, action)
                rew += env.reward(state) * env.delta_t 

            observations.append(obs)
            actions.append(action)
            rewards.append(rew)

        for r in reversed(rewards): # TODO: O(T^2) implementation, can be done in O(T) initilizing g to a 0 vector and updating it at each step
            G = r + G * gamma
            g.insert(0, G)

        num_steps = len(g)
        #Update policy
        grads_W1 = 0
        grads_W2 = 0
        grads_b1 = 0
        grads_b2 = 0
        
        for t in range(0, num_steps):
            policy.backward(t, g[t])
            grads_W1+=policy.grad_W1
            grads_W2+=policy.grad_W2
            grads_b1+=policy.grad_b1
            grads_b2+=policy.grad_b2

        policy.update(grads_W1/num_steps, grads_W2/num_steps, grads_b1/num_steps,grads_b2/num_steps)



