# -*- coding: utf-8 -*-

import numpy as np
from .delay_embed import delay_embed
from misc import neighbors, dist, maxent_part, parallel_map

__all__ = ['hFD', 'katz', 'dim_prob', 'afn', 'fnn']


def hFD(a, k_max): #Higuchi FD

    L = []
    x = []
    N = len(a)

    for k in range(1,k_max):
        Lk = 0
        for m in range(0,k):
            #we pregenerate all idxs
            idxs = np.arange(1,int(np.floor((N-m)/k)),dtype=np.int32)
            Lmk = np.sum(np.abs(a[m+idxs*k] - a[m+k*(idxs-1)]))
            Lmk = (Lmk*(N - 1)/(((N - m)/ k)* k)) / k
            Lk += Lmk

        L.append(np.log(Lk/(m+1)))
        x.append([np.log(1.0/ k), 1])

    (p, r1, r2, s)=np.linalg.lstsq(x, L)
    return p[0]


def katz(a):

    n = len(a)-1
    L = np.hypot(np.diff(a), 1).sum() # Sum of distances
    d = np.hypot(a - a[0], np.arange(len(a))).max() # furthest distance from first point
    return np.log10(n) / (np.log10(d/L) + np.log10(n))


def dim_prob(data_vec, tau_vec, dim_vector, info_thresh):
    '''
    Find optimal dimension of delay embedding
    (Based on T. L. Carroll and J. M. Byers, Chaos, 2017)
    
    INPUT
    -----
    data_vec : 1D vector of data
    tau_vec : vector of possible delays
    dim_vec : vector of possible embedding dimensions
    
    OUTPUT
    ----
    p_matrix is dim_vec x tau_vec matrix of probabilities 
    '''
       
    from tqdm import tqdm_notebook as tqdm
    
    #table of eigenvalues limit of random process
    import scipy.io
    eval_lims = scipy.io.loadmat('eigenvalue_table.mat')['eigenvalue_table']
    
    p_matrix = np.zeros([len(dim_vector),len(tau_vec)])
    for idim, D in enumerate(tqdm(dim_vector)): # loop for dimensions    
        for itau, tau in enumerate(tqdm(tau_vec)): # loop for delays           
     
            embed_data = delay_embed(data_vec,D,tau,'sym') #delay embedding         
                            
            total_out = 0 # clusters where evals larger than expected at random
            nclust = 0 # total clusters
            Xmean, Xstd, centers, dist_list = maxent_part(embed_data,D,info_thresh)   
            
            for ic in range(len(centers)):
                X = embed_data[dist_list[ic],:]
                k = len(dist_list[ic])
                
                # find covariance matrix
                X = X - np.ones([k,1]).dot(np.mean(X,0)[None,:])
                X = X/np.std(X, ddof=1)
                cv = np.transpose(X).dot(X)/k
                ceig = np.linalg.eig(cv)[0]
                
                # eigenvalues for random process              
                e_low = eval_lims[k-1, 2*D-2]
                e_high = eval_lims[k-1, 2*D-1]
           
                i_out = 0 # 1 if at least 1 eigenvalue outside limits
          
                if (ceig > e_high).any() or (ceig < e_low).any():
                    i_out=1

                total_out = total_out+i_out # total outside limits
                nclust = nclust + 1 # total clusters so far

            p_matrix[idim,itau] = total_out/nclust 
                
    return p_matrix


def afn(x, dim=[1], tau=1, metric='chebyshev', window=10, maxnum=None,
        parallel=True):
    """Averaged false neighbors algorithm.

    This function implements the averaged false neighbors method
    described by Cao (1997) to estimate the minimum embedding dimension
    required to embed a scalar time series.

    Parameters
    ----------
    x : array
        1-D scalar time series.
    dim : int array (default = [1])
        Embedding dimensions for which E(d) and E^*(d) should be
        computed.
    tau : int, optional (default = 1)
        Time delay.
    metric : string, optional (default = 'chebyshev')
        Metric to use for distance computation.  Must be one of
        "cityblock" (aka the Manhattan metric), "chebyshev" (aka the
        maximum norm metric), or "euclidean".
    window : int, optional (default = 10)
        Minimum temporal separation (Theiler window) that should exist
        between near neighbors.
    maxnum : int, optional (default = None (optimum))
        Maximum number of near neighbors that should be found for each
        point.  In rare cases, when there are no neighbors that are at a
        nonzero distance, this will have to be increased (i.e., beyond
        2 * window + 3).
    parallel : bool, optional (default = True)
        Calculate E(d) and E^*(d) for each d in parallel.

    Returns
    -------
    E : array
        E(d) for each of the d's.
    Es : array
        E^*(d) for each of the d's.
    """
    if parallel:
        processes = None
    else:
        processes = 1

    return parallel_map(_afn, dim, (x,), {
                              'tau': tau,
                              'metric': metric,
                              'window': window,
                              'maxnum': maxnum
                              }, processes).T

    
def _afn(d, x, tau=1, metric='chebyshev', window=10, maxnum=None):
    """Return E(d) and E^*(d) for a single d.

    Returns E(d) and E^*(d) for the AFN method for a single d.  This
    function is meant to be called from the main afn() function.  See
    the docstring of afn( for more.)
    """
    # We need to reduce the number of points in dimension d by tau
    # so that after reconstruction, there'll be equal number of points
    # at both dimension d as well as dimension d + 1.
    y1 = delay_embed(x[:-tau], d, tau)
    y2 = delay_embed(x, d + 1, tau)

    # Find near neighbors in dimension d.
    index, dists = neighbors(y1, metric=metric, window=window,
                                  maxnum=maxnum)

    # Compute the magnification and the increase in the near-neighbor
    # distances and return the averages.
    E = dist(y2, y2[index], metric=metric) / dists
    Es = np.abs(y2[:, -1] - y2[index, -1])

    return np.mean(E), np.mean(Es)    


def fnn(x, dim=[1], tau=1, R=10.0, A=2.0, metric='euclidean', window=10,
        maxnum=None, parallel=True):
    """Compute the fraction of false nearest neighbors.

    Implements the false nearest neighbors (FNN) method described by
    Kennel et al. (1992) to calculate the minimum embedding dimension
    required to embed a scalar time series.

    Parameters
    ----------
    x : array
        1-D real input array containing the time series.
    dim : int array (default = [1])
        Embedding dimensions for which the fraction of false nearest
        neighbors should be computed.
    tau : int, optional (default = 1)
        Time delay.
    R : float, optional (default = 10.0)
        Tolerance parameter for FNN Test I.
    A : float, optional (default = 2.0)
        Tolerance parameter for FNN Test II.
    metric : string, optional (default = 'euclidean')
        Metric to use for distance computation.  Must be one of
        "cityblock" (aka the Manhattan metric), "chebyshev" (aka the
        maximum norm metric), or "euclidean".  Also see Notes.
    window : int, optional (default = 10)
        Minimum temporal separation (Theiler window) that should exist
        between near neighbors.
    maxnum : int, optional (default = None (optimum))
        Maximum number of near neighbors that should be found for each
        point.  In rare cases, when there are no neighbors that are at a
        nonzero distance, this will have to be increased (i.e., beyond
        2 * window + 3).
    parallel : bool, optional (default = True)
        Calculate the fraction of false nearest neighbors for each d
        in parallel.

    Returns
    -------
    f1 : array
        Fraction of neighbors classified as false by Test I.
    f2 : array
        Fraction of neighbors classified as false by Test II.
    f3 : array
        Fraction of neighbors classified as false by either Test I
        or Test II.

    Notes
    -----
    The FNN fraction is metric depended for noisy time series.  In
    particular, the second FNN test, which measures the boundedness of
    the reconstructed attractor depends heavily on the metric used.
    E.g., if the Chebyshev metric is used, the near-neighbor distances
    in the reconstructed attractor are always bounded and therefore the
    reported FNN fraction becomes a nonzero constant (approximately)
    instead of increasing with the embedding dimension.
    """
    if parallel:
        processes = None
    else:
        processes = 1
        
    return parallel_map(_fnn, dim, (x,), {
                              'tau': tau,
                              'R': R,
                              'A': A,
                              'metric': metric,
                              'window': window,
                              'maxnum': maxnum
                              }, processes).T
    
def _fnn(d, x, tau=1, R=10.0, A=2.0, metric='euclidean', window=10, maxnum=None):
    """Return fraction of false nearest neighbors for a single d.

    Returns the fraction of false nearest neighbors for a single d.
    This function is meant to be called from the main fnn() function.
    See the docstring of fnn() for more.
    """
    # We need to reduce the number of points in dimension d by tau
    # so that after reconstruction, there'll be equal number of points
    # at both dimension d as well as dimension d + 1.
    y1 = delay_embed(x[:-tau], d, tau)
    y2 = delay_embed(x, d + 1, tau)

    # Find near neighbors in dimension d.
    index, ndist = neighbors(y1, metric=metric, window=window, maxnum=maxnum)

    # Find all potential false neighbors using Kennel et al.'s tests.
    f1 = np.abs(y2[:, -1] - y2[index, -1]) / ndist > R    
    f2 = dist(y2, y2[index], metric=metric) / np.std(x) > A
    f3 = f1 | f2

    return np.mean(f1), np.mean(f2), np.mean(f3)    