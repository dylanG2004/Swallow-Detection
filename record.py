import time
import csv
import sys
from adxl355 import Adxl355

FS = 119 #sample rate

def record(output_file, label, duration):
	accelerometer = Adxl355() #initialise sensor

	device_id = accelerometer.read_register(0x00) # should return 0xAD if connected
	print(f"Sensor connected! Device ID: {hex(device_id)}")
	samples = [] # empty list to store recorded samples
	if label == 1: # prints the following instructions depending if its a swallow or a rest
		print(f"\nRecording SWALLOW session for {duration} seconds")
		print("Swallow naturally every 3-4 seconds")
	else:
		print(f"\nRecording REST session for {duration} seconds")
		print("Sit completely still")

	print("\nStarting in 3 seconds...") # countdown
	time.sleep(1)
	print("2...")
	time.sleep(1)
	print("1...")
	time.sleep(1)
	print("GO!\n")

	start = time.time() # records the start time
	elapsed = 0 # to track how much seconds have past

	while time.time() - start < duration: # recording loop that lasts until duration time ends
		ax, ay, az = accelerometer.get_axis() # reads sensor values
		samples.append([ax, ay, az, label]) # match readings to labels
		time.sleep(1/FS) # enforcing sample rate

		new_elapsed = int(time.time() - start) # tracking elapsed seconds to live print 
		if new_elapsed != elapsed:
			elapsed = new_elapsed
			remaining = duration - elapsed
			if remaining > 0:
				print(f"Live... {remaining} second(s) remaining")
			else:
				print("Done")

	with open(output_file, "w", newline="") as f: # open csv file to write
		writer = csv.writer(f)
		writer.writerow(["ax","ay","az","label"]) # write headers row
		writer.writerows(samples) #  write recorded samples

	real_fs = len(samples)/duration # calculate sample rate to ensure it matches
	print(f"Done! Saved {len(samples)} samples to {output_file}")
	print(f"Actual sample rate: {real_fs:.1f} Hz")
	print(f"Expected ~{duration * 200} samples at 200Hz")

	if label == 1:
		approx_swallows = duration // 4
		print(f"Approximately {approx_swallows} swallows captured")

	print(f"Expected ~{duration * FS} samples, got {len(samples)}")

def main():
	if len(sys.argv) != 4:
		print("Usage: python record.py <output_file> <label> <duration>")
		print("Examples:")
		print(" python record.py data/swallow_001.csv 1 15")
		print(" python record.py data/rest_001.csv 0 60")
		sys.exit(1)

	output_file = sys.argv[1] # file path
	label = int(sys.argv[2]) # label(0 or 1)
	duration = int(sys.argv[3]) # duration in seconds

	if label not in (0, 1): # check if label is 0 or 1
		print("Error: label must be 0 (rest) or 1 (swallow)")
		sys.exit(1)

	if duration <= 0: # check if duration is valid
		print("Error: duration must be a positive number")
		sys.exit(1)

	record(output_file, label, duration)

if __name__ == "__main__":
	main()
