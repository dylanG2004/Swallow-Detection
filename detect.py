import time
import joblib
import numpy as np
from scipy.signal import welch, butter, filtfilt
from scipy.stats import skew, kurtosis
from scipy.integrate import trapezoid
from adxl355 import Adxl355

MODEL_PATH = "swallow_model.joblib" # path of model
FS = 119

def highpass_filter(signal, fs, cutoff=0.5):
	b, a = butter(4, cutoff / (fs / 2), btype='high')
	return filtfilt(b, a, signal)

def bandpower(x, fs, fmin, fmax):
	f, pxx = welch(x, fs=fs, nperseg=min(len(x), 256))
	mask = (f >= fmin) & (f <= fmax)
	return np.trapezoid(pxx[mask], f[mask])

def verify_swallow(ax, ay, az, fs):
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)

	rms = np.sqrt(np.mean(mag**2))
	if rms < 0.01:
		return False

	peak_to_peak = np.max(mag) - np.min(mag)
	if peak_to_peak < 0.05:
		return False

	low_band = bandpower(mag, fs, 0.5, 20.0)
	high_band = bandpower(mag, fs, 20.0, 50.0)
	if high_band > low_band:
		return False

	if skew(ax) > 0.5:
		return False

	return True

def find_swallow_peak(ax, ay, az, fs):
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)

	half_win = int(fs * 0.5 / 2)
	energy = np.zeros(len(mag))

	for i in range(len(mag)):
		start = max(0, i - half_win)
		end = min(len(mag), i + half_win)
		energy[i] = np.sum(mag[start:end]**2) / (end - start)

	peak_idx = np.argmax(energy)
	peak_time = peak_idx / fs
	mean_energy = np.mean(energy)
	peak_energy = energy[peak_idx]

	if peak_energy > mean_energy * 2.0:
		return peak_time
	return None

def extract_features(ax, ay, az, fs):
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)
	feats = []
	for sig in (ax, ay, az, mag):
		sig = sig.astype(np.float64)
		feats += [
			np.mean(sig),
			np.std(sig),
			np.min(sig),
			np.max(sig),
			np.ptp(sig),
			np.sum(sig),
			skew(sig),
			kurtosis(sig),
			bandpower(sig, fs, 0.5, 5.0),
			bandpower(sig, fs, 5.0, 20.0),
			bandpower(sig, fs, 20.0, 50.0),
		]
	return np.array(feats, dtype=np.float32)

def main():
	print("Loading model...") # load the model
	data = joblib.load(MODEL_PATH)
	model = data["model"]
	fs = data["fs"]
	win = data["win"]
	hop = data["hop"]

	print("Initialising sensor...")
	accelerometer = Adxl355()
	device_id = accelerometer.read_register(0x00)
	print(f"Sensor connected! Device ID: {hex(device_id)}")
	print("\nReady! Waiting for swallows...")
	print("Press Ctrl+c to stop\n")
	buffer_ax = [] # rolling buffers that store the data
	buffer_ay = []
	buffer_az = []
	swallow_count = 0
	last_swallow_time = 0
	COOLDOWN = 2.0 # cooldown to prevent detecting the same swallow
	rejected_count = 0

	try:
		while True:
			ax, ay, az = accelerometer.get_axis() # read sample from sensor
			buffer_ax.append(ax)
			buffer_ay.append(ay)
			buffer_az.append(az)
			time.sleep(1/FS)

			if len(buffer_ax) >= win: # attempt detection when buffer has enough samples for 1s window
				window_ax = np.array(buffer_ax[-win:]) # extract most recent sample from buffer
				window_ay = np.array(buffer_ay[-win:])
				window_az = np.array(buffer_az[-win:])
				features = extract_features( # compute feature vector for this window
					window_ax, window_ay, window_az, fs
				).reshape(1, -1) # reshape as 2D array
				prediction = model.predict(features)[0] # predicts if 1 or 0
				probability = model.predict_proba(features)[0][1] # confidence probability
				now = time.time()

				if prediction == 1 and probability > 0.90: # only proceed if 90% confident
					if verify_swallow(window_ax, window_ay, window_az, fs): # physiological verification
						peak_time = find_swallow_peak(window_ax, window_ay, window_az, fs) # find exact peak
						if peak_time is not None:
							if now - last_swallow_time > COOLDOWN: # only count if cooldown time has ended
								swallow_count += 1
								last_swallow_time = now
								print(f"Swallow detected! "
									f"(total: {swallow_count})")
						else:
							rejected_count += 1
							print(f"Possible swallow rejected by verification "
								f"(rejected: {rejected_count})")

				buffer_ax = buffer_ax[hop:] # slide buffer forward by hop window
				buffer_ay = buffer_ay[hop:]
				buffer_az = buffer_az[hop:]
	except KeyboardInterrupt: # Ctrl + C to stop
		print(f"\nStopped. Total swallows detected: {swallow_count}")
		print(f"Total rejections: {rejected_count}")

if __name__ == "__main__":
	main()
