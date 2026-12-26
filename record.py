import sounddevice as sd
from scipy.io.wavfile import write
import wavio as wv
from fft import fft
import numpy as np
import matplotlib.pyplot as plt
from band_pass_filter import band_filter

freq = 16000
duration = 3

record = sd.rec(duration*freq, samplerate=16000,channels = 2)
sd.wait()

x_left = record[:,0]
x_right = record[:,1]
N = duration*freq
N_fft = 1
while N_fft < N:
    N_fft *= 2

x_left = np.pad(x_left, (0,N_fft - N))
x_right = np.pad(x_right, (0,N_fft - N))



fft_left = fft(x_left)
fft_right = fft(x_right)

A_left = abs(fft_left)
A_right = abs(fft_right)

L = 1601

filter_man = band_filter(85,165,freq,L)
filter_women = band_filter(165,250,freq,L)
filter_chil = band_filter(250,400,freq,L)

y_man = np.convolve(x_left,filter_man, mode="same")
y_women = np.convolve(x_left,filter_women, mode="same")
y_chil = np.convolve(x_left,filter_chil, mode="same")

E_man = np.sum(y_man**2)
E_women = np.sum(y_women**2)
E_chil = np.sum(y_chil**2)

if E_man == max(E_man, max(E_women,E_chil)):
    print("Man")
elif E_women == max(E_man, max(E_women,E_chil)):
    print("Woman")
else:
    print("small")


