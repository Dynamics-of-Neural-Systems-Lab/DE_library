#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from scipy.integrate import odeint, ode
from DE_library import ODE_library

__all__ = [
    "solve_ODE",
    "simulate_ODE",
    "simulate_phase_portrait",
    "simulate_trajectories",
    "add_noise",
    "sample_2d",
]

def solve_ODE(f, jac, time_points, initial_conditions, solver='standard'):
    """
    Solve an ODE using the specified solver.

    Parameters:
        f (callable): ODE function.
        jac (callable): Jacobian of the ODE function.
        time_points (array): Time steps for the solution.
        initial_conditions (array): Initial condition of the ODE.
        solver (str): Solver type ('standard' or 'zvode').

    Returns:
        tuple: Solution and its derivatives.
    """
        
    if solver == "standard":
        solution = odeint(f, initial_conditions, time_points, Dfun=jac, tfirst=True)
        derivatives = [f(t, x) for t, x in zip(time_points, solution)]
        
    elif solver == "zvode":
        integrator = ode(f, jac).set_integrator("zvode", method="bdf")
        # r.set_integrator('dopri5')
        integrator.set_initial_value(initial_conditions, time_points[0])
          
        #Run ODE integrator
        solution, derivatives = [initial_conditions], [f(0.0, initial_conditions)]
        
        for t in time_points[1:]:
            integrator.integrate(t)
            solution.append(np.real(integrator.y))
            derivatives.append(f(t, np.real(integrator.y)))
    else:
        raise ValueError("Unsupported solver type. Choose 'standard' or 'zvode'.")
        
    return np.vstack(solution), np.vstack(derivatives)


def simulate_ODE(model, time_points, initial_conditions, parameters=None, **noise_pars):
    """
    Load ODE functions and simulate the system.

    Parameters:
        model (str): Name of the ODE model in ODE_library.
        time_points (array): Time steps for evaluation.
        initial_conditions (array): Initial conditions of the system.
        parameters (dict, optional): Parameters for the ODE model.
        noise_params (dict, optional): Noise parameters.

    Returns:
        tuple: Solution and its derivatives.
    """
    
    f, jac = ODE_library.load_ODE(model, parameters=parameters)
    X, Xprime = solve_ODE(f, jac, time_points, initial_conditions)

    if noise_pars != {}:
        X = add_noise(X, **noise_pars)
        
    return X, Xprime


def simulate_phase_portrait(model, X0_range, grid_size=100, sampling_method='uniform', parameters=None, seed=0, **noise_pars):
    """
    Compute the phase portrait of an ODE system.

    Parameters:
        model (str): Name of the ODE model in ODE_library.
        X0_range (list): 2D range of initial conditions [[x_min, y_min], [x_max, y_max]].
        grid_size (int): Number of grid points.
        sampling_method (str): Sampling method ('uniform' or 'random').
        parameters (dict, optional): Parameters for the ODE model.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple: Grids and vector fields (X, Y, U, V).
    """
    
    assert len(X0_range)==2, 'Works only in 2D.'

    f, _ = ODE_library.load_ODE(model, parameters=parameters)
    X, Y = sample_2d(grid_size, X0_range, sampling_method, seed=seed)
    print(np.array(f(0, [X[0,0], Y[0,0]])).shape)
    U, V = np.vectorize(lambda x, y: f(0, [x, y]))(X, Y)
    
    return X, Y, U, V


def simulate_trajectories(model, X0_range, t=1, parameters=None, **noise_pars):
    """
    Compute trajectories from the given initial conditions.

    Parameters
    ----------
    Same as in simulate_ODE(), except:
    X0_range : list(list)
        List of initial conditions.

    Returns
    -------
    X_list : list(list)
        Solution for all trajectories.
    Xprime_list : list
        Time derivative of solution for all trajectories.

    """

    print(parameters)
    X_list, Xprime_list = [], []    
    for initial_conditions in X0_range:
        X, Xprime = simulate_ODE(model, t, initial_conditions, parameters=parameters, **noise_pars)
        X_list.append(X)
        Xprime_list.append(Xprime)
    
    return X_list, Xprime_list
    

def add_noise(X, **noise_pars):
    """
    Add noise to trajectories

    Parameters
    ----------
    X : np array
        Trajectories.
    **noise_pars : additional keyword argument to specify noise parameters

    Returns
    -------
    X : len(t)xlen(X0) numpy array
        Trajectory.

    """
    
    if noise_pars['noise'] == 'Gaussian':
        mu = noise_pars['mu']
        sigma = noise_pars['sigma']
        X += np.random.normal(mu, sigma, size = X.shape)
    else:
        raise ValueError("Unsupported noise type.")
        
    return X


def sample_2d(num_points=100, interval=[[-1, -1], [1, 1]], method="uniform", seed=0):
    """
    Sample points in a 2D area.

    Parameters:
        num_points (int): Number of points to sample.
        interval (list): Range for sampling [[x_min, y_min], [x_max, y_max]].
        method (str): Sampling method ('uniform' or 'random').
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple: 2D grids or sampled points.
    """
    if method == "uniform":
        x = np.linspace(interval[0][0], interval[1][0], int(np.sqrt(num_points)))
        y = np.linspace(interval[0][1], interval[1][1], int(np.sqrt(num_points)))
        return np.meshgrid(x, y)
    elif method == "random":
        np.random.seed(seed)
        points = np.random.uniform(low=interval[0], high=interval[1], size=(num_points, 2))
        return points[:, 0], points[:, 1]
    else:
        raise ValueError("Unsupported sampling method.")