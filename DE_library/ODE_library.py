#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import sys

"""
Library of standard dynamical systems
"""

__all__ = [
    "load_ODE",
    "fun_pendulum",
    "fun_vanderpol",
    "fun_lorenz",
    "fun_rossler",
    "fun_duffing",
]

def load_ODE(model, parameters=None):
    """
    Load an ODE system and its Jacobian.

    Parameters
    ----------
    model : str
        Name of the ODE system defined in ODE_library.py.
    parameters : dict, optional
        Parameters for the ODE system. Defaults to None.

    Returns
    -------
    f : callable
        ODE function.
    jac : callable
        Jacobian of the ODE function.

    Raises
    ------
    AttributeError
        If the specified model name does not exist.
    """
    try:
        func = getattr(sys.modules[__name__], f"fun_{model}")
    except AttributeError:
        raise AttributeError(f"Model '{model}' not found. Ensure it is defined as 'fun_{model}'.")

    if parameters is None:
        f, jac = func()
    else:
        f, jac = func(parameters)

    return f, jac




def load_ODE_brian2(model, parameters=None):
    """
    Load an ODE system, parameters and reset conditions for use in Brian2.

    Parameters
    ----------
    model : str
        Name of the ODE system defined in ODE_library.py.
    parameters : dict, optional
        Parameters for the ODE system. Defaults to None.

    Returns
    -------
    eqs : str
        Equations of the ODE system.
    reset : str
        Reset conditions for the ODE system.
    threshold : str
        Threshold conditions for the ODE system.
    par : dict
        Parameters for the ODE system.

    Raises
    ------
    AttributeError
        If the specified model name does not exist.
    """
    
    try:
        func = getattr(sys.modules[__name__], f"fun_{model}")
    except AttributeError:
        raise AttributeError(f"Model '{model}' not found. Ensure it is defined as 'fun_{model}'.")

    if parameters is None:
        eqs, reset, threshold, par = func()
    else:
        eqs, reset, threshold, par = func(parameters)

    return eqs, reset, threshold, par


# =============================================================================
# Codimension 1 bifurcations in 1D
# =============================================================================
def fun_saddle_node(par = {'mu': 1}):
    """prototypical system exhibiting a saddle node bifurcation at mu=0"""
    
    def f(t, X):
        x, y = X
        f1 = par['mu'] - x**2
        f2 = -y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [-2*x, 0.0]
        df2 = [0.0, -1.0]
        
        return df1, df2
    
    return f, jac
    

def fun_transcritical_pitchfork(par = {'mu': 1}):
    """parrototypical system exhibiting a *transcritical* pitchfork bifurcation at mu=0"""
    
    def f(t, X):
        x, y = X
        f1 = par['mu']*x - x**2
        f2 = -y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [par['mu']-2*x, 0.0]
        df2 = [0.0, -1.0]
        
        return df1, df2
    
    return f, jac
    
    
def fun_supcritical_pitchfork(par = {'mu': 1}):
    """prototypical system exhibiting a *supercritical* pitchfork bifurcation at mu=0"""
    
    def f(t, X):
        x, y = X
        f1 = par['mu']*x - x**3
        f2 = -y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [par['mu']-3*x**2, 0.0]
        df2 = [0.0, -1.0]
        
        return df1, df2
    
    return f, jac
    
    
def fun_subcritical_pitchfork(par = {'mu': 1}):
    """prototypical system exhibiting a *subcritical* pitchfork bifurcation at mu=0"""
    
    def f(t, X):
        x, y = X
        f1 = par['mu']*x + x**3
        f2 = -y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [par['mu']+3*x**2, 0.0]
        df2 = [0.0, -1.0]
        
        return df1, df2
    
    return f, jac
    
    
# =============================================================================
# Codimension 1 bifurcations in 2D
# =============================================================================
def fun_supcritical_hopf(par = {'mu': 1., 'omega': 1., 'b': 1.}):
    """System exhibiting a *supercritical* Hopf bifurcation at mu=0, while
    keeping other parameters constant"""
    
    def f(t, X):
        x, y = X
        f1 = (par['mu'] - x**2 - y**2)*x - par['omega']*y
        f2 = (par['mu'] - x**2 - y**2)*y + par['omega']*x
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [par['mu'] - 3*x**2 - y**2, -2*x*y - par['omega']]
        df2 = [-2*x*y - par['omega'], par['mu'] - x**2 - 3*y**2]
        
        return df1, df2
    
    return f, jac
    
    
def fun_subcritical_hopf(par = {'mu': 1., 'omega': 1., 'b': 1.}):
    """prototypical system exhibiting a *subcritical* Hopf bifurcation at mu=0
    as mu increases"""
    
    def f(t, X):
        x, _ = X
        f1 = par['mu']*x + x**3 - x**5
        f2 = par['omega'] + par['b']*x**2
        
        return f1, f2
    
    def jac(t, X):
        x, _ = X
        df1 = [par['mu']+3*x**2-5*x**4, 0.0]
        df2 = [2*par['b']*x, 0.0]
        
        return df1, df2
    
    return f, jac


def fun_saddle_node_of_cycles(par = {'mu': -1., 'omega': 1., 'b': 1.}):
    """Saddle node bifurcation of cycles at mu=-1/4"""
    
    def f(t, X):
        r, _ = X
        f1 = par['mu']*r + r**3 - r**5
        f2 = par['omega'] + par['b']*r**2
        
        return f1, f2
    
    def jac(t, X):
        r, _ = X
        df1 = [par['mu'] + 3*r**2 - 5*r**4, 0.0]
        df2 = [2*par['b']*r, 0.0]
        
        return df1, df2
    
    return f, jac


def fun_infinite_period(par = {'mu'}):
    """System exhibiting an infinite-period bifurcation at mu=1"""
    
    def f(t, X):
        r, theta = X
        f1 = r*(1-r**2)
        f2 = par['mu'] - np.sin(theta)
        
        return f1, f2
    
    def jac(t, X):
        r, theta = X
        df1 = [1-r**2 - 2*r, 0.0]
        df2 = [0.0, -np.cos(theta)]
        
        return df1, df2
    
    return f, jac


def fun_homoclinic(par = {'mu'}):
    """System exhibiting an homoclinic bifurcation at mu=-0.8645"""
    
    def f(t, X):
        x, y = X
        f1 = y
        f2 = par['mu'] + x - x**2 + x*y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [0.0, 1.0]
        df2 = [1.0 - 2*x + y, x]
        
        return df1, df2
    
    return f, jac

def fun_pendulum(par = {'b': 0.0, 'g': 9.81, 'l': 1.0, 'm': 1.0}):
    """Simple damped pendulum without forcing"""
    
    def f(t, X):
        x, y = X
        f1 = y
        f2 = -(par['b']/par['m'])*y - par['g']*np.sin(x)
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [0.0, 1.0]
        df2 = [-par['g']*np.cos(x), -par['b']/par['m']]
              
        return df1, df2
    
    return f, jac

def fun_vanderpol(par = {'mu': 1.}):
    """Van der Pol oscillator exhibiting a degenerate Hopf bifurcation"""
    
    def f(t, X):
        x, y = X
        f1 = y
        f2 = par['mu']*(1-x**2)*y - x
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [0.,                     1.             ]
        df2 = [-2.*par['mu']*x*y - 1., -par['mu']*x**2]
        
        return df1, df2

    return f, jac


def fun_duffing(par = {'alpha': 1., 'beta': 1., 'gamma': .1, 'delta': 2., 'omega': 1., 'tau': 1.}):
    """Duffing oscillator"""
    
    def f(t, X):
        x, y, z = X
        f1 = y/par['tau']
        f2 = (-par['delta']*y - par['alpha']*x - par['beta']*x**3 + par['gamma']*np.cos(z))/par['tau']
        f3 = par['omega']
        
        return f1, f2, f3
    
    def jac(t, X):
        x, y, z = X
        df1 = [0., 1./par['tau'], 0.]
        df2 = [(-par['alpha'] - 3*par['beta']*x**2)/par['tau'], 
                -par['delta']/par['tau'], 
                -par['gamma']*np.sin(z)/par['tau']]
        df3 = [0., 0., 0.]

        return df1, df2, df3

    return f, jac


def fun_brusselator(par = {'a': 1.0, 'b': 1.0}):
    """Brusselator"""
    
    def f(t, X):
        x, y = X
        f1 = 1 - (par['b']+1)*x - par['a']*x**2*y
        f2 = par['b']*x + par['a']*x**2*y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [-(par['b']+1)*x - 2*par['a']*x*y, - par['a']*x**2]
        df2 = [par['b'] + 2*par['a']*x*y, par['a']*x**2]

        return df1, df2

    return f, jac


# =============================================================================
# Codimension 2 bifurcation in 2D
# =============================================================================
def fun_bogdanov_takens(par = {'beta1': -0.1, 'beta2': 0.0}):
    """Bogdanov-Takens system"""
    
    def f(t, X):
        x, y = X
        f1 = y
        f2 = par['beta1'] + par['beta2']*x + x**2 - x*y
        
        return f1, f2
    
    def jac(t, X):
        x, y = X
        df1 = [0., 1.]
        df2 = [par['beta2'] + 2*x - y, -x]

        return df1, df2

    return f, jac


# =============================================================================
# Chaotic systems in 3D
# =============================================================================
def fun_double_pendulum(par = {'b': 0.05, 'g': 9.81, 'l1': 1.0, 'l2': 1.0, 'm1': 1.0, 'm2': 1.0}):
    """Double pendulum"""

    g, l1, l2, m1, m2, b = par['g'], par['l1'], par['l2'], par['m1'], par['m2'], par['b']
    
    def f(t, X):
        theta1, theta2, w1, w2 = X
        
        # Common terms
        delta = theta2 - theta1
        denom1 = (m1 + m2) * l1 - m2 * l1 * np.cos(delta) ** 2
        denom2 = (l2 / l1) * denom1

        # Equations of motion
        f1 = w1
        f2 = w2
        f3 = (
            m2 * l1 * w1**2 * np.sin(delta) * np.cos(delta) +
            m2 * g * np.sin(theta2) * np.cos(delta) +
            m2 * l2 * w2**2 * np.sin(delta) -
            (m1 + m2) * g * np.sin(theta1)
        ) / denom1 - b * w1
        
        f4 = (
            -l2 / l1 * m2 * l2 * w2**2 * np.sin(delta) * np.cos(delta) +
            (m1 + m2) * g * np.sin(theta1) * np.cos(delta) -
            (m1 + m2) * l1 * w1**2 * np.sin(delta) -
            (m1 + m2) * g * np.sin(theta2)
        ) / denom2 - b * w2
        
        return f1, f2, f3, f4
    
    def jac(t, X):
        theta1, theta2, w1, w2 = X
        
        delta = theta2 - theta1
        denom1 = (m1 + m2) * l1 - m2 * l1 * np.cos(delta) ** 2
        denom2 = (l2 / l1) * denom1
        # Recompute f3 for use in the Jacobian
        f3 = (
            m2 * l1 * w1**2 * np.sin(delta) * np.cos(delta) +
            m2 * g * np.sin(theta2) * np.cos(delta) +
            m2 * l2 * w2**2 * np.sin(delta) -
            (m1 + m2) * g * np.sin(theta1)
        ) / denom1 - b * w1
        
        df1 = [0, 1, 0, 0]
        df2 = [0, 0, 0, 1]
        df3 = [(-m2 * g * np.cos(theta2) * np.cos(delta) + (m1 + m2) * g * np.cos(theta1)) / denom1
            - (-2 * m2 * l1 * np.sin(delta) * np.cos(delta)) * f3 / denom1, 
              (m2 * g * np.cos(theta2) * np.cos(delta) - m2 * g * np.sin(theta2)) / denom1, 
              -b,
              0]
        df4 = [((m1 + m2) * g * np.cos(theta1) * np.cos(delta) - (m1 + m2) * g * np.sin(theta1)) / denom2, 
               ((m1 + m2) * g * np.cos(theta1) * np.cos(delta) - (m1 + m2) * g * np.sin(theta2)) / denom2, 
               0, 
               -b]
        
        return df1, df2, df3, df4
    
    return f, jac


def fun_lorenz(par = {'sigma': 10.0, 'beta': 8/3.0, 'rho': 28.0, 'tau': 1.0}):
    """Lorenz system"""
    
    def f(t, X):
        x, y, z = X
        f1 = par['sigma']*(y - x)/par['tau']
        f2 = (x*(par['rho'] - z) - y)/par['tau']
        f3 = (x*y - par['beta']*z)/par['tau']
        
        return f1, f2, f3
    
    def jac(t, X):
        x, y, z = X
        df1 = [-par['sigma']/par['tau'], par['sigma']/par['tau'], 0.]
        df2 = [(par['rho'] - z)/par['tau'], -1./par['tau'], -x/par['tau']]
        df3 = [y/par['tau'], x/par['tau'], -par['beta']/par['tau']]
        
        return df1, df2, df3
                
    return f, jac            
    

def fun_rossler(par = {'a': 0.15, 'b': 0.2, 'c': 10.0}):
    """Rossler system"""
    
    def f(t, X):
        x, y, z = X
        f1 = -y - z
        f2 = x + par['a']*y
        f3 = par['b'] + z * (x - par['c'])
        
        return f1, f2, f3
    
    def jac(t, X):
        x, y, z = X
        df1 = [0.,      -1, -1 ]
        df2 = [1,   par['a'],  0.]
        df3 = [z,       0.,  x ]
        
        return df1, df2, df3

    return f, jac

# =============================================================================
# Higher dimensional oscillators
# =============================================================================
def fun_oscillations_on_torus(par = {'omega1': 2.,
                                     'omega2': 4. ,
                                     'K1': 0.5,
                                     'K2': 0.2}):
    """Two-component Kuramoto model"""
    def f(t, X):
        t1, t2 = X
        f1 = par['omega1'] + par['K1']*np.sin(t2-t1)
        f2 = par['omega2'] + par['K2']*np.sin(t1-t2)
        
        return f1, f2
    
    def jac(t, X):
        t1, t2 = X
        df1 = [-par['K1']*np.cos(t2-t1)*t1, par['K1']*np.cos(t2-t1)*t2]
        df2 = [par['K2']*np.cos(t1-t2)*t1, -par['K2']*np.cos(t1-t2)*t2]

        return df1, df2

    return f, jac


def fun_kuramoto(par = {'W': np.array([28, 19, 11, 9, 2, 4]), 
                        'K': np.array([[ 0,   -0.5, -0.5, -0.5,  1,   -0.5],
                                       [-0.5,  0,   -0.5, -0.5, -0.5,  1  ],
                                       [-0.5, -0.5,  0,    1,   -0.5, -0.5],
                                       [-0.5, -0.5,  1,    0,   -0.5, -0.5],
                                       [ 1,   -0.5, -0.5, -0.5,  0,   -0.5],
                                       [-0.5,  1,   -0.5, -0.5, -0.5,  0  ]])}    
                 ):
    """Kuramoto oscillator 
    d/dt(\theta_i) + \sum_j K_ij sin(\theta_j-\theta_i)

    Given the presetup, the system is a 6D Kuramoto model with 6 oscillators.
    The coupling matrix is given by K, and the natural frequencies are given by W.
    To get a n-dimensional Kuramoto model, set W to a n-dimensional vector and K to a n x n matrix.
    """
    
    def f(t, X):
        Xt = X[:, None]
        dX = X-Xt
        phase = par['W'].astype(float)
        phase += (par['K']*np.sin(dX)).sum(1)

        return phase
    
    def jac(t, X):

        Xt = X[:, None]
        dX = X-Xt
        
        phase = par['K']*np.cos(dX)
        phase -= np.diag(phase.sum(0))

        return phase

    return f, jac
 
    
def fun_righetti_ijspeert(par = {'a', 'alpha', 'mu', 'K', 'omega_swing', 'omega_stance'}):
    """Righetti-Ijspeert phase oscillator"""

    def f(t, X):
        x = np.array(X[:6])
        y = np.array(X[6:])
            
        omega = par['omega_stance'] + (par['omega_swing'] - par['omega_stance']) / (1+np.exp(par['a']*y))            
        R = par['alpha']*(par['mu'] - x**2 - y**2)
            
        return (R*x - omega*y).tolist() + (R*y + omega*x + par['K'].dot(y)).tolist()

    def jac(t, X):
        x = np.array(X[:6])
        y = np.array(X[6:])
            
        omega = par['omega_stance'] + (par['omega_swing'] - par['omega_stance']) / (1+np.exp(par['a']*y))            
        R = par['alpha']*(par['mu'] - x**2 - y**2)
        
        dX = np.zeros([12,12])
        dX[6:11,6:11] = par['K']
        for i in range(6):
            dX[i,i]     = - 2*par['alpha']*x[i]**2 + R[i] 
            dX[i,i+6]   = - 2*par['alpha']*x[i]*y[i] - omega[i] + (omega[i]-par['omega_stance'])**2*par['a']*np.exp(par['a']*y[i])/(par['omega_swing']-par['omega_stance'])*y[i] 
            dX[i+6,i]   = - 2*par['alpha']*x[i]*y[i] + omega[i]
            dX[i+6,i+6] = - 2*par['alpha']*y[i]*2 + R[i] - (omega[i]-par['omega_stance'])**2*par['a']*np.exp(par['a']*y[i])/(par['omega_swing']-par['omega_stance'])*x[i]
            
        return dX.tolist()

    return f, jac

# =============================================================================
# Hysteresis
# =============================================================================
def fun_cdc2_cyclin(par = {'a1':1,'a2':1,'b1':200,'b2':10,'K1':30,'K2':1,'gamma1':4,'gamma2':4,'nu':1}):
    """Cdc2-Cyclin B/Wee1 System. Exhibits hysteresis y1 steady, when varying 
    \nu between 0 and 2 and back"""
    def f(t, X):
        x1, x2, y1, y2 = X
        f1 =  par['a1']*x2 - (par['b1']*x1*(par['nu']*y1)**par['gamma1'])/(par['K1']+(par['nu']*y1)**par['gamma1'])
        f2 = -par['a1']*x2 + (par['b1']*x1*(par['nu']*y1)**par['gamma1'])/(par['K1']+(par['nu']*y1)**par['gamma1'])
        f3 =  par['a2']*y2 - (par['b2']*y1*x1**par['gamma2'])/(par['K2']+x1**par['gamma2'])
        f4 = -par['a2']*y2 + (par['b2']*y1*x1**par['gamma2'])/(par['K2']+x1**par['gamma2'])
        
        return f1, f2, f3, f4

    return f, None


def fun_cdc2_cyclin_reduced(par = {'a1':1,'a2':1,'b1':200,'b2':10,'K1':30,'K2':1,'gamma1':4,'gamma2':4,'nu':1}):
    """Cdc2-Cyclin B/Wee1 System. Exhibits hysteresis y1 steady, when varying 
    \nu between 0 and 2 and back"""
    def f(t, X):
        x1, y1 = X
        f1 =  par['a1']*(1-x1) - (par['b1']*x1*(par['nu']*y1)**par['gamma1'])/(par['K1']+(par['nu']*y1)**par['gamma1'])
        f2 =  par['a2']*(1-y1) - (par['b2']*y1*x1**par['gamma2'])/(par['K2']+x1**par['gamma2'])
        
        return f1, f2

    return f, None




def fun_izhikevich(par = {'a': 0.02,
                            'b': 0.2,
                            'c': -65., 
                            'd': 8.,
                            'I': 0.}):
    """Izhikevich neuron model with constant input I"""


    """
    Note: The Izhikevich model is a simplified model of spiking neurons.
    The standard solvers don't natively handle spike resets.
    The reset function is provided to handle the spike reset condition.

    Options:
    - Find a solver that can handle events (e.g., scipy.integrate.solve_ivp with events) and loop the integration
    after each spike.
    - Use brian2 or similar libraries that are designed for spiking neuron models. docs: brian2.readthedocs.io
    """
    
    def f(t, X):
        v, u = X
        f1 = 0.04*v**2 + 5*v + 140 - u + par['I']
        f2 = par['a']*(par['b']*v - u)
        
        return f1, f2
    
    def jac(t, X):
        v, u = X
        df1 = [0.08*v + 5, -1]
        df2 = [par['a']*par['b'], -par['a']]
        
        return df1, df2
    
    def reset(X):
        v, u = X
        if v >= 30:
            v = par['c']
            u = u + par['d']
        return v, u
    
    # Note: The reset function is not used in the standard ODE solvers.
    # It is provided for completeness and can be used in custom solvers or simulations that handle events.
    return f, jac





def fun_izhikevich_brian2 (par = {'a': 0.02,
                            'b': 0.2,
                            'c': -65., 
                            'd': 8.,
                            'I': 10.}):
    """Izhikevich neuron model with constant input I
        Format to use in brian2"""

    eqs = '''
        dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
        du/dt = a*(b*v - u)/ms : 1
        I : 1
        a : 1
        b : 1
        c : 1
        d : 1'''
    
    reset = '''
        v=c;
        u+=d
        '''
    
    threshold = 'v > 30'

    return eqs, reset, threshold, par