import numpy as np
import sounddevice as sd
from scipy.signal import butter, sosfiltfilt

fs = 48000
fc = 0
N_fft = 1024
N_cp = 256
N_pream = 2048

pos_bins = list(range(1,32))
neg_bins = list(range(1024-32,1024))
pilot_bins = [8,24, 1000,1016]

data_bins = [k for k in pos_bins + neg_bins if k not in pilot_bins]
N_training = len(data_bins)

def encode_message(message):
    bits = "".join(format(byte,"08b") for byte in message.encode("utf-8"))
    return bits

def qam16(bit):
    b0 = bit[0]
    b1 = bit[1]
    b2 = bit[2]
    b3 = bit[3]
    return (1 - 2*b0)*b1 + 1j*(1-2*b2)*b3

def ofdm_mapping(data):
    N_data = len(data)
    data = np.pad(data, (0,N_training - N_data), mode = 'constant', constant_values = 0)
    ofdm_grid = np.zeros(N_fft, dtype = np.complex128)
    ofdm_grid[pilot_bins] = 1.0 + 0j
    ofdm_grid[data_bins] = data
    return ofdm_grid

def header(message):
    N_mess = len(message)
    header_bits = format(N_mess,"016b")
    header_symbols = np.array([ (2*int(b) - 1) for b in header_bits],dtype = complex)
    ofdm_header = ofdm_mapping(header_symbols)
    header_time = np.fft.ifft(ofdm_header)