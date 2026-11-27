import math


class Env():
    def __init__(self, theta, x_c, F_t, M, m, K, e=1, g=9.81):

        self.theta = theta 
        self.d_theta = 0
        self.dd_theta = 0

        self.x_c  = x_c 
        self.d_x = 0
        self.dd_x = 0

        self.F_t = F_t
        self.M = M
        self.m = m
        self.K = K
        self.e=e
        self.g=g

        self.state = {
            'theta'     : self.theta,
            'd_theta'   : self.d_theta,
            'dd_theta'  : self.dd_theta,
            'x_c'       : self.x_c,
            'd_x'       : self.d_x,
            'dd_x'      : self.dd_x,
            'F_t'       : self.F_t,
            'M'         : self.M,
            'm'         : self.m,
            'K'         : self.K,
            'e'         : self.e,
            'g'         : self.g,}

        self.obs = {
                'sin_theta': math.sin(self.theta),
                'cos_theta': math.cos(self.theta),
                'd_theta'  : self.d_theta, 
                'x_c'      : self.x_c,
                'd_x_c'    : self.d_x}

    @staticmethod
    def integrator(state, action):
        dd_theta_new = action / state.m # TODO: check if acition should be accelleration instead of force
        d_theta_new = state.d_theta + dd_theta_new
        theta_new = state.theta + d_theta_new

        N = state.m * state.e * (dd_theta_new * math.cos(theta_new) - d_theta_new**2 * math.sin(theta_new))


        

