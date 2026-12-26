import numpy as np


def fft(sample):
    N = len(sample)
    if N == 1:
        return sample.astype(complex)
    even = fft(sample[::2])
    odd = fft(sample[1::2])
    X = np.zeros(N,dtype=complex)
    for k in range(N // 2):
        w = np.exp(-2j*np.pi*k/N)

        X[k] = even[k] + odd[k]*w
        X[k + N//2] = even[k] - w*odd[k]

    return X

x = np.array([1,2,3,4,5,6,7,8])

my_fft = fft(x)
np_fft = np.fft.fft(x)
print(np.allclose(my_fft, np_fft))



