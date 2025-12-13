import math
import scipy.stats

def black_schoales_premium(S,K,r,T,v):

    if T<= 0:
        return max(0,S-K)

    d1 = math.log(S/K)
    d1 = d1+((r+((v**2)/2))*T)
    d1 = d1/math.sqrt(T)
    d1 = d1/v

    d2 = d1 - (v*math.sqrt(T))

    N1 = scipy.stats.norm.cdf(d1)
    N2 = scipy.stats.norm.cdf(d2)

    C1 = S*N1
    C2 = K*((math.e)**(-r*T))*N2

    C = C1-C2
    return C