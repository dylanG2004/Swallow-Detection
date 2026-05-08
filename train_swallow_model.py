import os
import glob
import numpy as np
import pandas as pd # used to read csv files in
from scipy.signal import welch, butter, filtfilt
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split # used to split data into training and testing
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression # the classifier
from sklearn.metrics import classification_report, confusion_matrix # evaluation
import joblib # used to save model

DATA_DIR = "data"
MODEL_OUT = "swallow_model.joblib"

FS = 119
WIN_SEC = 1.0 # window length
HOP_SEC = 0.25 # hop between window length
WIN = int(FS * WIN_SEC) # 119 samples per window
HOP = int(FS * HOP_SEC) # 30 samples between windows

LABEL_COL = "label" # name of label column in csv
AX_COL, AY_COL, AZ_COL = "ax", "ay", "az" # names of axis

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

def extract_features(ax, ay, az, fs):
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)
	feats = []
	for sig in (ax, ay, az, mag): # compute 11 features for each of the 4 signals
		sig = sig.astype(np.float64)
		feats += [
			np.mean(sig), # average value
			np.std(sig), # how much the signal varies
			np.min(sig), # smallest value
			np.max(sig), # maximum value
			np.ptp(sig), # peak to peak range
			np.sum(sig**2) / len(sig), # RMS energy
			skew(sig), # signal symmetry
			kurtosis(sig), # sharpness of signal peaks
			bandpower(sig, fs, 0.5, 5.0), # frequency ranges
			bandpower(sig, fs, 5.0, 20.0),
			bandpower(sig, fs, 20.0, 50.0),
		]
	return np.array(feats, dtype=np.float32)

def windowed_dataset(df, fs, win, hop):
	ax = df[AX_COL].to_numpy() # extract raw signal arrays from the dataframe
	ay = df[AY_COL].to_numpy()
	az = df[AZ_COL].to_numpy()
	y = df[LABEL_COL].to_numpy()

	X_list, y_list = [], []
	kept_swallow = 0 # count of verified swallows
	dropped_swallow = 0 # binned swallows

	for start in range(0, len(df) - win +1, hop): # slide window across signal
		end = start + win
		ax_win = ax[start:end]
		ay_win = ay[start:end]
		az_win = az[start:end]
		y_win = y[start:end]
		label = 1 if np.any(y_win == 1) else 0 # label window as 1 if any sample is labelled as 1

		if label == 1:
			kept_swallow += 1 # when verified include in training data

		X_list.append(extract_features(ax_win, ay_win, az_win, fs)) # extract features from this window and add to training data
		y_list.append(label)

	if dropped_swallow > 0:
		print(f" Verified: {kept_swallow} swallow windows kept, "
			f"{dropped_swallow} binned")

	return np.vstack(X_list), np.array(y_list, dtype=np.int32)

def load_all_data(data_dir):
	files = glob.glob(os.path.join(data_dir, "*.csv")) # find all csv files in the data folder
	if not files:
		raise FileNotFoundError(f"No CSV files found in {data_dir}/")

	X_all, y_all = [], []
	for fp in files:
		df = pd.read_csv(fp) # load data into pandas dataframe

		required = {AX_COL, AY_COL, AZ_COL, LABEL_COL} # check columns are present
		missing = required - set(df.columns)
		if missing:
			raise ValueError(f"{fp} misssing columns: {missing}")

		X, y = windowed_dataset(df, FS, WIN, HOP) # extract features from this file
		X_all.append(X)
		y_all.append(y)

		print(f"Loaded {fp}: windows={len(y)} swallows={int(y.sum())}")
	return np.vstack(X_all), np.concatenate(y_all) # stack all files into one dataset

def main():
	X, y = load_all_data(DATA_DIR) # load training data from the folder

	X_train, X_test, y_train, y_test = train_test_split( # split data 80% for training and 20% for testing
		X, y, test_size=0.2, random_state=42, stratify=y
	)

	clf = Pipeline([ # build pipeline
		("scaler", StandardScaler()), # normalises features to mean zero
		("lr", LogisticRegression(max_iter=2000, class_weight="balanced")) # classifies windows as swallow or rest, class weight is balanced to compensate for rest outnumbering swallow windows
	])

	clf.fit(X_train, y_train) # train model on training set
	y_pred = clf.predict(X_test) # generate predictions on the held out test set

	print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred)) # print evaluation matrix
	print("\nReport:\n", classification_report(y_test, y_pred, digits=3))

	joblib.dump({ # save pipeline
		"model": clf,
		"fs": FS,
		"win": WIN,
		"hop": HOP
	}, MODEL_OUT)

	print(f"\nSaved model to: {MODEL_OUT}")

if __name__ == "__main__":
	main()
