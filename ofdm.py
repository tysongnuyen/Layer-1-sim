import numpy as np
import matplotlib.pyplot as plt


d = 0.5
Nr = 32

N = 100000

X = np.random.randn(Nr,N) + 1j*np.random.randn(Nr,N)

soi_thetas = np.linspace(15,30,10)/180 *np.pi
null_thetas = np.linspace(45,60,10)/180 *np.pi

R_inv = np.linalg.pinv(np.cov(X))

s = []

for s_theta in soi_thetas:
    s.append(np.exp(2j * np.pi * d * np.arange(Nr) * np.sin(s_theta)).reshape(-1,1))

for s_n in null_thetas:
    s.append(np.exp(2j * np.pi * d * np.arange(Nr) * np.sin(s_n)).reshape(-1,1))

C = np.concatenate(s, axis = 1)
f = np.asarray([1] * len(soi_thetas) + [0] * len(null_thetas))

w = R_inv @ C @ np.linalg.pinv(C.conj().T @ R_inv @ C) @ f
print(w)

B = np.abs(w.conj().T @ s)
B = 20*np.log10(B)
print(B)