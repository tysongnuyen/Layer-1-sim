import numpy as np
import sounddevice as sd


fs = 48000
fc = 2000

N_fft = 1024
N_cp = 256
N_pream = 2048

pos_bins = list(range(1, 32))
neg_bins = list(range(992, 1024))
pilot_bins = [7, 21, 999, 1013]

data_bins = [
    k for k in pos_bins + neg_bins
    if k not in pilot_bins
]

N_training = len(data_bins)

message = "Toi la Nguyen Hong Anh"
bits = "".join(format(byte, "08b") for byte in message.encode("utf-8"))


left = len(bits) % 4
if left != 0:
    bits += "0" * (4-left)


def ofdm_mapping(data):
    N_data = len(data)
    if(N_data < N_training):
        data = np.pad(data,(0,N_training - N_data),mode = 'constant',constant_values=0)
    ofdm_grid = np.zeros(N_fft, dtype = np.complex128)
    ofdm_grid[pilot_bins] = 1.0 + 0j
    ofdm_grid[data_bins] = data
    return ofdm_grid

def qam16(bit):
    b0, b1, b2, b3 = (int(b) for b in bit)
    i_val = (1 - 2 * b0) * (1 + 2 * b1)
    q_val = (1 - 2 * b2) * (1 + 2 * b3)
    return i_val + 1j * q_val

def header(message):
    message_len = len(message)
    header_bits = format(message_len, "016b")

    header_symbols = np.array([ -(1-2*int(b)) for b  in header_bits], dtype=complex)
    ofdm_header = ofdm_mapping(header_symbols)
    header_time = np.fft.ifft(ofdm_header)
    return np.concatenate([header_time[-N_cp:],header_time])

def header_decode(rx_header,H_est):
    Y_header = np.fft.fft(rx_header)
    X_header = Y_header[data_bins] / H_est
    X_header = X_header[:16]
    header_bits = "".join( str(int(s.real > 0)) for s in X_header )
    payload_length = int(header_bits,2)
    return payload_length

transmit = []
for i in range(0,len(bits),4):
    transmit.append(qam16(bits[i:i+4]))
a = np.asarray(transmit,dtype = np.complex128)

#Preamable
f0 = 2000
f1 = -2000
T_prem = N_pream/fs
mu = (f1-f0)/T_prem
t_pre = np.arange(N_pream)/fs
premable = np.exp(2j * np.pi *(f0*t_pre + 0.5*mu*t_pre**2))
premable *= np.hanning(N_pream)


#Training symbol
N_training = N_training
X_training = np.ones(N_training,dtype=np.complex128)
ofdm_training = ofdm_mapping(X_training)
training_time = np.fft.ifft(ofdm_training)
training_data = np.concatenate((training_time[-N_cp:], training_time))
premable *= (
    np.sqrt(np.mean(np.abs(training_time)**2))
    / np.sqrt(np.mean(np.abs(premable)**2))
)


#data
ofdm_data = ofdm_mapping(a)
ofdm_header = header(message)
#frame
time_signal = np.fft.ifft(ofdm_data)
time_signal = np.concatenate((premable,training_data,ofdm_header,time_signal[-N_cp:],time_signal),axis = 0)
t = np.arange(len(time_signal)) / fs
# Up conversion
passband = np.real(time_signal * np.exp(1j * 2 * np.pi * fc * t))

audio = 0.5 * passband / np.max(np.abs(passband))

silence = np.zeros(int(0.2 * fs))

test_audio = np.tile(
    np.concatenate([audio, silence]),
    10
)

sd.play(test_audio, fs)
sd.wait()





# ==========================================
# RECEIVER - DIGITAL LOOPBACK
# ==========================================
from scipy.signal import butter, sosfiltfilt
import matplotlib.pyplot as plt

# Subcarrier configuration
pos_bins = list(range(1, 32))
neg_bins = list(range(N_fft - 32, N_fft))
pilot_bins = [7, 21, N_fft - 25, N_fft - 11]
active_bins = pos_bins + neg_bins
data_bins = [k for k in active_bins if k not in pilot_bins]

#Check bandwidth là để kiểm tra xem bandwidth max mà chúng 
freqs = np.fft.fftfreq(N_fft, d=1/fs)
bandwidth = np.max(abs(freqs[active_bins]))
if bandwidth >= min(fc, fs/2 - fc):
    raise ValueError("Spectrum overlap: check fc and N_fft")


# 1. Downconversion
received = audio.copy()
t_rx = np.arange(len(received)) / fs

baseband = 2 * received * np.exp(-2j * np.pi * fc * t_rx)

# 2. Low-pass filter
cutoff = min(fc, fs/2 - fc)

sos = butter(
    8, cutoff,
    btype="lowpass",
    fs=fs,
    output="sos"
)

baseband = sosfiltfilt(
    sos, np.pad(baseband, (512, 512))
)[512:-512]

preamble_start = 0
train_start = preamble_start + N_pream
header_start = train_start + N_fft + N_cp
data_start = header_start + N_fft + N_cp

header_data = baseband[header_start + N_cp: data_start]
rx_data = baseband[data_start + N_cp:data_start + N_cp + N_fft]
rx_training = baseband[train_start + N_cp:header_start]



# 5. FFT
Y_training = np.fft.fft(rx_training)
Y_data = np.fft.fft(rx_data)

# 6. Channel estimation
H_est = (Y_training[data_bins]/ ofdm_training[data_bins])

payload_len = header_decode(header_data,H_est)* 8 // 4

X_est = Y_data[data_bins] / H_est

# Remove padding
X_est = X_est[:payload_len]

# 8. 16-QAM demapping
def qam16_demapping(symbol):
    i = symbol.real
    q = symbol.imag

    b0 = int(i < 0)
    b1 = int(abs(i) > 2)
    b2 = int(q < 0)
    b3 = int(abs(q) > 2)

    return f"{b0}{b1}{b2}{b3}"

decoded_bits = "".join(
    qam16_demapping(s) for s in X_est
)

# 9. Bits -> Message
decoded_bytes = bytes(
    int(decoded_bits[i:i+8], 2)
    for i in range(0, len(decoded_bits), 8)
)

decoded_message = decoded_bytes.decode(
    "utf-8", errors="replace"
)

# 10. Evaluation
bit_errors = sum(
    tx != rx
    for tx, rx in zip(bits, decoded_bits)
)

ber = bit_errors / len(bits)

print("\n========== RECEIVER ==========")
print("Original message:", message)
print("Decoded message :", decoded_message)
print("Bit errors      :", bit_errors)
print("BER             :", ber)

# 11. Constellation
plt.figure(figsize=(7, 7))

plt.scatter(
    a.real, a.imag,
    marker="x",
    label="Transmitted"
)

plt.scatter(
    X_est.real, X_est.imag,
    facecolors="none",
    edgecolors="red",
    label="Received"
)

plt.xlabel("In-phase")
plt.ylabel("Quadrature")
plt.title("16-QAM Constellation")
plt.axis("equal")
plt.grid()
plt.legend()
plt.show()
