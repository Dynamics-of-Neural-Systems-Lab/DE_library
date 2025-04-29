# -*- coding: utf-8 -*-


import numpy as np
from scipy import stats
from scipy.spatial import cKDTree as KDTree
import scipy.special as scp
from scipy.spatial import distance
from sklearn.metrics import pairwise_distances

__all__ = ['dist', 'gprange', 'maxent_part', 'neighbors', 'nhoodsize',
           'parallel_map', 'rescale', 'spectrum', 'statcheck']


def dist(x, y, metric='chebyshev'):
    """Compute the distance between all sequential pairs of points.

    Paramters
    ---------
    x : ndarray
        Input array.
    y : ndarray
        Input array.
    metric : string, optional (default = 'chebyshev')
        Metric to use while computing distances.

    Returns
    -------
    d : ndarray
        Array containing distances.
    """
    func = getattr(distance, metric)
    return np.asarray([func(i, j) for i, j in zip(x, y)])


def gprange(start, end, num=100):
    """Return a geometric progression between start and end.

    Returns a geometric progression between start and end (inclusive).

    Parameters
    ----------
    start : float
        Starting point of the progression.
    end : float
        Ending point of the progression.
    num : int, optional (default = 100)
        Number of points between start and end (inclusive).

    Returns
    -------
    gp : array
        Required geometric progression.
    """
    if end / start > 0:
        ratio = (end / start) ** (1.0 / (num - 1))
    elif end / start < 0 and num % 2 == 0:
        ratio = -abs(end / start) ** (1.0 / (num - 1))
    else:
        raise ValueError('If start and end have different signs, '
                         'a real ratio is possible iff num is even.')

    return start * ratio ** np.arange(num)


def maxent_part(data, D, info_thresh):
    '''
    Cluster data by maximising the information in each cluster
    (Based on T. L. Carroll and J. M. Byers, PRE, 2016)
    
    INPUT
    -----
    data : 
        data vector
    D : 
        dimension of the data
        
    OUTPUT
    ------
    Xmean : numpy array
        mean coordinate of each cluster
    Xstd : numpy array
        sd of each cluster
    centers : list or integers
        index of point (in data) whose neighbours form clusters
    dlist : list or arrays
        list of distances from center to points in neighbourhood
    '''
    
    n = np.shape(data)[0] # length of embedded signal
    used_number = 0 # number of points used so far
    used_list = np.zeros([n,1]) # list of points used so far for clustering
    Xmean = np.zeros([len(used_list),D])
    Xstd  = np.zeros([len(used_list),D])
    centers = []
    dlist = []
    
    while used_number < 0.95*n: #loop until 95% of points used
                
        # pick next center from unused points
        ulist = np.where(used_list==0)[0]
        icp_u = int(np.floor(len(ulist)*np.random.rand(1)))
        #icp_u = 0 #debug
        centers.append(ulist[icp_u])
                
        # find distance from center point to all other points
        dist = pairwise_distances(data, data[centers[-1]:centers[-1]+1,:])
        dist_list = np.argsort(dist,axis = 0)
                
        # Theiler exclusion: exclude points that are consecutive in time       
        diffs = np.diff(dist_list, axis = 0)
        dlt = np.where(np.abs(diffs) == 1)[0]
        dist_list = np.delete(dist_list, dlt + 1) 
        
        k = nhoodsize(data,dist_list,D,info_thresh)
               
        used_list[dist_list[:k]] = 1
        used_number = np.sum(used_list)   
          
        X = data[dist_list[:k],:]
        Xstd[centers[-1],:] = np.std(X,0)
        Xmean[centers[-1],:] = np.mean(X,0)  
        dlist.append(dist_list[:k])
        
    Xstd  =  Xstd[~np.all(Xmean == 0, axis=1)]
    Xmean = Xmean[~np.all(Xmean == 0, axis=1)]
           
    return Xmean, Xstd, centers, dlist


def neighbors(y, ind=[], nn=1, include=True, metric='chebyshev', window=0, maxnum=None):
    """
    Finds the nearest neighbors of all points in the given array using
    SciPy's KDTree search.

    Parameters
    ----------
    y : ndarray
        N-dimensional array containing time-delayed vectors.
    ind : integer array
        indices of points whose neighbours are needed
    nn : int
    	number of nearest neighbours to return
    metric : string, optional (default = 'chebyshev')
        Metric to use for distance computation.  Must be one of
        "cityblock" (aka the Manhattan metric), "chebyshev" (aka the
        maximum norm metric), or "euclidean".
    window : int, optional (default = 0)
        Minimum temporal separation (Theiler window) that should exist
        between near neighbors.  This is crucial while computing
        Lyapunov exponents and the correlation dimension.
    maxnum : int, optional (default = None (optimum))
        Maximum number of near neighbors that should be found for each
        point.  In rare cases, when there are no neighbors that are at a
        nonzero distance, this will have to be increased (i.e., beyond
        2 * window + 3).

    Returns
    -------
    index : array
        Array containing indices of near neighbors.
    dist : array
        Array containing near neighbor distances.
    """
    if metric == 'cityblock':
        p = 1
    elif metric == 'euclidean':
        p = 2
    elif metric == 'chebyshev':
        p = np.inf
    else:
        raise ValueError('Unknown metric.  Should be one of "cityblock", '
                         '"euclidean", or "chebyshev".')
        
    if ind==[]:
        ind = np.arange(len(y))
        
    tree = KDTree(y)
    n = len(y)

    if not maxnum:
        maxnum = np.max([(window + 1) + 1 + (window + 1),nn])
    else:
        maxnum = max(1, maxnum)

    if maxnum >= n:
        raise ValueError('maxnum is bigger than array length.')

    dists, indices = [], []
    for i, x in enumerate(y[ind,:]):
        for k in range(nn+1, maxnum + 2):
            dist, index = tree.query(x, k=k, p=p)
            valid = (np.abs(index - i) > window) & (dist > 0)
            if not include:
                print(valid)
                valid = valid and  not np.isin(index,ind)
            
            if np.count_nonzero(valid)>=nn:
                dists.append(dist[valid][:nn])
                indices.append(index[valid][:nn])
                break

            if k == (maxnum + 1):
                raise Exception('Could not find any near neighbor with a '
                                'nonzero distance.  Try increasing the '
                                'value of maxnum.')
    return indices, dists


def nhoodsize(embed_data,dist_list,D,info_thresh):
    '''
    Find number of nearest neighbours to a point in a given dimension D such 
    that the information in the bin is larger than what would be expected if
    the data way uniformly distributed.
    
    INPUT
    -----
    embed_data :  numpy array
        delay-embedded data
        
    dist_list : 1D numpy array
        list of pairwise distance from center to all other points
        
    D : int
        dimension of dataset
        
    info_thresh : float
        threshold of information comaprion
            
    OUTPUT
    ------
    k : int
        number of nearest neighbours to include in cluster
    '''
    n_parti = 2**D
    k = D + 1 # minimum # points in cluster - then increase k 
                # i.e., nhood size until info condition is violated
    dkfunc = 0 # information function - partition cost
    n = embed_data.shape[0] # length of embedded signal
    while dkfunc < info_thresh and k < n-1:
        k = k + 1
                    
        dk = dist_list[:k]
        #diagonal points
        xmax = np.max(embed_data[dk,:],0) #vertex with lowest coords
        xmin = np.min(embed_data[dk,:],0) #vertex with highest coords
                            
        if not (xmax==xmin).all(): # check to make sure max and min are not equal
            np_vec = np.zeros([k,1])
                        
            # turn point locations into box numbers
            for kd in range(D):
                np_vec = np_vec + np.floor((embed_data[dk,kd:kd+1] - xmin[kd]) / (xmax[kd] - xmin[kd]))*2**kd
                      
            np_vec = np_vec + 1

            prob_vec = np.zeros([n_parti,1]) #data distribution over partitions
            for kp in range(n_parti):
                prob_vec[kp] = (np_vec == kp+1).sum() 
                      
            rho0 = k/n_parti #uniform distribution over partitions
            dKL = 0 
            for kp in range(n_parti):
                dKL = dKL + (prob_vec[kp] - rho0)*scp.digamma(prob_vec[kp] + 0.5) \
                          - scp.gammaln(prob_vec[kp] + 0.5) \
                          + scp.gammaln(rho0 + 0.5)
                      
            dKL = dKL/np.sqrt(2)
            pen = n_parti*np.log2(n_parti) #penalty
            dkfunc = dKL - pen
            
    return k


def parallel_map(func, values, args=tuple(), kwargs=dict(), processes=None):
    """Uses Pool.apply_async() to provide a parallel version of map().
    Unlike Pool's map() which does not let you accept arguments and/or
    keyword arguments, this one does.

    Parameters
    ----------
    func : function
        This function will be applied on every element of values in
        parallel.
    values : array
        Input array.
    args : tuple, optional (default: ())
        Additional arguments for func.
    kwargs : dictionary, optional (default: {})
        Additional keyword arguments for func.
    processes : int, optional (default: None)
        Number of processes to run in parallel.  By default, the output
        of cpu_count() is used.

    Returns
    -------
    results : array
        Output after applying func on each element in values.
    """
    # True single core processing, in order to allow the func to be executed in
    # a Pool in a calling script.
    if processes == 1:
        return np.asarray([func(value, *args, **kwargs) for value in values])

    from multiprocessing import Pool

    pool = Pool(processes=processes)
    results = [pool.apply_async(func, (value,) + args, kwargs)
               for value in values]

    pool.close()
    pool.join()

    return np.asarray([result.get() for result in results])


def rescale(x, interval=(0, 1)):
    """Rescale the given scalar time series into a desired interval.

    Rescales the given scalar time series into a desired interval using
    a simple linear transformation.

    Parameters
    ----------
    x : array_like
        Scalar time series.
    interval: tuple, optional (default = (0, 1))
        Extent of the interval specified as a tuple.

    Returns
    -------
    y : array
        Rescaled scalar time series.
    """
    x = np.asarray(x)
    if interval[1] == interval[0]:
        raise ValueError('Interval must have a nonzero length.')

    return (interval[0] + (x - np.min(x)) * (interval[1] - interval[0]) /
            (np.max(x) - np.min(x)))


def spectrum(x, dt=1.0, detrend=False):
    """Return the power spectrum of the given time series.

    Returns the power spectrum of the given time series.  This function
    is a very simple implementation that does not involve any averaging
    or windowing and assumes that the input series is periodic.  For
    real-world data, use scipy.signal.welch() for accurate estimation of
    the power spectrum.

    Parameters
    ----------
    x : array
        1-D real input array of length N containing the time series.
    dt : float, optional (default = 1.0)
        Sampling time (= 1/(sampling rate)).
    detrend : bool, optional (default=False)
        Subtract the mean from the series (i.e., a constant detrend).

    Returns
    -------
    freqs : array
        Array containing frequencies k/(N*dt) for k = 1, ..., N/2.
    power : array
        Array containing P(f).

    Example
    -------
    >>> signal = np.random.random(1024)
    >>> power = spectrum(signal)[1]
    >>> np.allclose(np.mean(signal ** 2), np.sum(power))
    True

    The above example is just the Parseval's theorem which states that
    the mean squared amplitude of the input signal is equal to the sum
    of P(f).
    """
    N = len(x)

    if detrend:
        x = x - np.mean(x)

    # See Section 13.4 of Press et al. (2007) for the convention.
    power = 2.0 * np.abs(np.fft.rfft(x)) ** 2 / N ** 2
    power[0] = power[0] / 2.0
    if N % 2 == 0:
        power[-1] = power[-1] / 2.0

    freqs = np.fft.rfftfreq(N, d=dt)
    return freqs, power


def statcheck(x, bins=100):
    """Check for stationarity using a chi-squared test.

    Checks for stationarity in a time series using the stationarity
    test discussed by Isliker & Kurths (1993).

    Parameters
    ----------
    x : array
        Input time series
    bins : int, optional (default = 100)
        Number of equiprobable bins used to compute the histograms.

    Returns
    -------
    chisq : float
        Chi-squared test statistic.
    p : float
        p-value of the test computed according to the number of bins
        used and chisq, using the chi-squared distribution.  If it is
        smaller than the significance level (say, 0.05), the series is
        nonstationary.  (One should actually say we can reject the
        null hypothesis of stationarity at 0.05 significance level.)

    Notes
    -----
    The value of bins should be selected such that there is at least 5
    points in each bin.
    """
    if len(x) / bins <= 5:
        raise ValueError('Using %d bins will result in bins with '
                         'less than 5 points each.' % bins)

    # Use the m-quantile function to compute equiprobable bins.
    prob = np.arange(1.0 / bins, 1.0, 1.0 / bins)
    bins = np.append(stats.mstats.mquantiles(x, prob=prob), np.max(x))

    p_full = np.histogram(x, bins)[0]
    p_full = p_full / np.sum(p_full)

    y = x[:int(len(x) / 2)]
    observed = np.histogram(y, bins)[0]
    expected = len(y) * p_full

    return stats.chisquare(observed, expected)