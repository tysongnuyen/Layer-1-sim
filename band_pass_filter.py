import numpy as np

def band_filter(f1,f2,fs,L):
    M = L // 2
    n = np.arange(-M,M+1)

    w1 = 2*np.pi*f1/fs
    w2 = 2*np.pi*f2/fs

    h = np.zeros(L)

    for i in range(L):
        if n[i] == 0:
            h[i] = (w2 - w1)/np.pi
        else:
            h[i] = (1/(np.pi*n[i])) * (np.sin(w2*n[i]) - np.sin(w1*n[i]))

    return h