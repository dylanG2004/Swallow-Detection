import time
import csv
import sys
import numpy as np # used for calculations
from scipy.signal import welch, butter, filtfilt # for signal processing
from scipy.stats import skew # for skewness calculation
from scipy.integrate import trapezoid # for bandpower integration
from adxl355 import Adxl355

FS = 119
SWALLOW_WINDOW = 3.5
REST_BETWEEN = 8.0 # rest between each swallow
NUM_SWALLOWS = 10

def highpass_filter(signal, fs, cutoff=0.5): # 4th order butterworth highpass filter that removes frequencies below 0.5Hz
	b, a = butter(4, cutoff / (fs / 2), btype='high')
	return filtfilt(b, a, signal) # filtfilt applies filter forwards then backwards

def bandpower(x, fs, fmin, fmax): # estimates how much energy exists
	f, pxx = welch(x, fs=fs, nperseg=min(len(x), 256)) # uses welch method to average overlapping segments
	mask = (f >= fmin) & (f <= fmax) # mask to select frquencies within the band
	return np.trapezoid(pxx[mask], f[mask])

def verify_swallow(ax, ay, az, fs): # returns true if verified swallow
	ax = highpass_filter(ax, fs) # apply highpass filter
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2) # calculates magnitude from 3 axis's

	rms = np.sqrt(np.mean(mag**2))
	if rms < 0.01: # RMS must exceed minimum threshold
		return False

	peak_to_peak = np.max(mag) - np.min(mag)
	if peak_to_peak < 0.05: # peak to peak range must be big enough
		return False

	low_band = bandpower(mag, fs, 0.5, 20.0)
	high_band = bandpower(mag, fs, 20.0, 50.0)
	if high_band > low_band: # most energy must be in low frequency range
		return False

	if skew(ax) > 0.5: # skewness of anterior-posterior axis should be strongly positive
		return False

	return True

def find_swallow_samples(ax, ay, az, fs): # finds the verify swallow
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)

	half_win = int(fs * 0.5 / 2) # calculate rolling rms energy using 0.5 second sub window
	energy = np.zeros(len(mag))

	for i in range(len(mag)):
		start = max(0, i - half_win)
		end = min(len(mag), i + half_win)
		energy[i] = np.sum(mag[start:end]**2) / (end - start)

	peak_idx = np.argmax(energy) # sample with highest energy is the peak
	mean_energy = np.mean(energy)
	peak_energy = energy[peak_idx]

	labels = np.zeros(len(mag), dtype=int) # start with rest samples

	if peak_energy > mean_energy * 2.0: # only label as swallow if peak energy is 2x mean energy
		swallow_duration = int(fs * 1.0) # labels 1 second of samples around it
		start_idx = max(0, peak_idx - swallow_duration // 2)
		end_idx = min(len(mag), peak_idx + swallow_duration // 2)
		labels[start_idx:end_idx] = 1 # mark labels around it as 1

	return labels

def record_precise(output_file):
	accelerometer = Adxl355()
	device_id = accelerometer.read_register(0x00)
	print(f"Sensor connnected Device ID: {hex(device_id)}")
	samples = [] # stores all recorded samples
	swallow_times = [] # stores timestamps of each Go event

	print("\nStarting in 5...")
	time.sleep(5)
	print("\nRecording rest...") # recording initial 5s of rest
	start = time.time()
	session_start = start # very start of recording
	elapsed = 0

	while time.time() - start < 5.0:
		ax, ay, az = accelerometer.get_axis()
		timestamp = time.time() - session_start
		samples.append([ax, ay, az, 0, timestamp]) # all labels start as 0
		time.sleep(1 / FS)
		new_elapsed = int(time.time() - start)
		if new_elapsed != elapsed:
			elapsed = new_elapsed
			remaining = 5 - new_elapsed
			if remaining > 0:
				print(f"Rest... {remaining} second(s) remaining")

	for i in range(NUM_SWALLOWS): # loop through each swallow prompt
		print(f"\nSwallow {i+1} of {NUM_SWALLOWS}")
		print("5...")
		time.sleep(1)
		print("4...")
		time.sleep(1)
		print("3...")
		time.sleep(1)
		print("2...")
		time.sleep(1)
		print("1...")
		time.sleep(1)
		print("Go, Swallow now")

		go_time = time.time() - session_start
		swallow_times.append(go_time)

		segment_start = time.time()
		elapsed = 0
		swallow_phase_done = False # tracks when swallow window is done

		while time.time() - segment_start < REST_BETWEEN: # record rest between swallow windows
			ax, ay, az = accelerometer.get_axis()
			timestamp = time.time() - session_start
			samples.append([ax, ay, az, 0, timestamp])
			time.sleep(1 / FS)
			new_elapsed = int(time.time() - start)
			if new_elapsed != elapsed:
				elapsed = new_elapsed
				remaining = 5 - new_elapsed
				if SWALLOW_WINDOW - new_elapsed > 0:
					print(f"Recording swallows.." # print countdown
						f"{int(SWALLOW_WINDOW - new_elapsed) +1} second(s)")
			elif not swallow_phase_done:
				swallow_phase_done = True
				print("Swallow window is done")
			if swallow_phase_done and 0 < remaining <=int(REST_BETWEEN):
				return


	print("\nNow 5 seconds of rest")
	end_start = time.time()
	elapsed = 0
	while time.time() - end_start < 5.0:
		ax, ay, az = accelerometer.get_axis()
		timestamp = time.time() - session_start
		samples.append([ax, ay, az, 0, timestamp])
		time.sleep(1 / FS)
		new_elapsed = int(time.time() - start)
		if new_elapsed != elapsed:
			elapsed = new_elapsed
			remaining = 5 - new_elapsed
			if remaining > 0:
				print(f"Rest... {remaining} second(s) remaining")

	print("\nLabelling swallow windows") # now find exact swallow locations
	verified_count = 0
	unverified_count = 0
	indices_to_delete = set() # used to collect samples to delete

	for swallow_time in swallow_times:
		window_samples = []
		window_indices = []

		for i, row in enumerate(samples):
			if swallow_time <= row[4] <= swallow_time + SWALLOW_WINDOW: # row[4] is the stored timestamps
				window_samples.append(row)
				window_indices.append(i)

		if len(window_samples) < 10: # skip if not enough samples
			print(f" Swallow at {swallow_time:.1f}s: too few samples")
			for i in window_indices:
				indices.delete.add(i)
			continue

		ax_win = np.array([s[0] for s in window_samples]) # extract axis from window samples
		ay_win = np.array([s[1] for s in window_samples])
		az_win = np.array([s[2] for s in window_samples])

		if not verify_swallow(ax_win, ay_win, az_win, FS): # run verification function to check
			unverified_count += 1
			print(f" Swallow at {swallow_time:.1f}s: "
				f"failed verification - binning")
			for i in window_indices: # if fales add them to be deleted
				indices_to_delete.add(i)
			continue

		precise_labels = find_swallow_samples(ax_win, ay_win, az_win, FS) # run energy based peak detection to find which sample contains the swallow event
		swallow_found = int(np.sum(precise_labels))

		if swallow_found > 0:
			verified_count += 1
			print(f" Swallow at {swallow_time:.1f}s: "
				f"{swallow_found} samples precisely labelled")
			for idx, label in zip(window_indices, precise_labels): # apply the precise labels back to original samples list
				samples[idx][3] = int(label)
		else:
			unverified_count += 1
			print(f" Swallow at {swallow_time:.1f}s "
				f"no clear peak found - binning")
			for i in window_indices:
				indices_to_delete.add(i)
	print(f"\nRemoving {len(indices_to_delete)} unverified samples ")
	for i in sorted(indices_to_delete, reverse=True): # delete marked samples in reverse order to ensure indices remain valid as items are removed
		samples.pop(i)

	with open(output_file, "w", newline="") as f: # saves samples list to csv
		writer = csv.writer(f)
		writer.writerow(["ax", "ay", "az", "label"])
		for row in samples:
			writer.writerow(row[:4])

	total = len(samples) # print summary statistics
	swallow_samples = sum(1 for row in samples if row[3] == 1)
	rest_samples = total - swallow_samples

	print(f"\nDone Saved to {output_file}")
	print(f"Total samples: {total}")
	print(f"Swallow samples: {swallow_samples}")
	print(f"Rest samples: {rest_samples}")
	print(f"Precisely labelled: {verified_count}")
	print(f"Binned/rejected: {unverified_count}")
	if swallow_samples > 0:
		ratio = rest_samples / swallow_samples
		print(f"Ratio: {ratio:.1f} rest per swallow")

def main():
	output_file = sys.argv[1]
	record_precise(output_file)

if __name__ == "__main__":
	main()
