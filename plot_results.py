import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import welch, butter, filtfilt
from scipy.stats import skew, kurtosis
from scipy.integrate import trapezoid
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import learning_curve, train_test_split, StratifiedKFold
from sklearn.metrics import f1_score, log_loss # evaluation metrics
import joblib
import warnings

DATA_DIR = "data"
MODEL_OUT = "swallow_model.joblib"
PLOT_DIR = "plots" # folder where plots are saved
FS = 119
WIN_SEC = 1.0
HOP_SEC = 0.25
WIN = int(FS * WIN_SEC)
HOP = int(FS * HOP_SEC)
AX_COL, AY_COL, AZ_COL, LABEL_COL = "ax", "ay", "az", "label"

os.makedirs(PLOT_DIR, exist_ok=True) # creates folder if doesn't exist

FEATURE_NAMES = []
for axis in ("ax", "ay", "az", "mag"):
	for feat in ("mean", "std", "min", "max", "ptp", "rms", "skewness", "kurtosis", "bp_0.5-5Hz","bp_5-20Hz","bp_20-50Hz"): 
		FEATURE_NAMES.append(f"{axis}_{feat}")

def highpass_filter(signal, fs, cutoff=0.5):
	b, a = butter(4, cutoff / (fs / 2), btype="high")
	return filtfilt(b, a, signal)

def bandpower(x, fs, fmin, fmax):
	f, pxx = welch(x, fs=fs, nperseg=min(len(x), 256))
	mask = (f >= fmin) & ( f<= fmax)
	return trapezoid(pxx[mask], f[mask])

def extract_features(ax, ay, az, fs):
	ax = highpass_filter(ax, fs)
	ay = highpass_filter(ay, fs)
	az = highpass_filter(az, fs)
	mag = np.sqrt(ax**2 + ay**2 + az**2)
	feats = []
	for sig in (ax, ay, az, mag):
		sig = sig.astype(np.float64)
		feats += [
			np.mean(sig), np.std(sig), np.min(sig), np.max(sig),
			np.ptp(sig), np.sum(sig**2) / len(sig),
			skew(sig), kurtosis(sig),
			bandpower(sig, fs, 0.5, 5.0),
			bandpower(sig, fs, 5.0, 20.0),
			bandpower(sig, fs, 20.0, 50.0),
		]
	return np.array(feats, dtype=np.float32)

def windowed_dataset(df, fs, win, hop):
	ax = df[AX_COL].to_numpy()
	ay = df[AY_COL].to_numpy()
	az = df[AZ_COL].to_numpy()
	y = df[LABEL_COL].to_numpy()
	X_list, y_list = [], []
	for start in range(0, len(df) - win + 1, hop):
		end = start + win
		label = 1 if np.mean(y[start:end]) >= 0.3 else 0
		X_list.append(extract_features(ax[start:end], ay[start:end], az[start:end], fs))
		y_list.append(label)
	return np.vstack(X_list), np.array(y_list, dtype=np.int32)

def load_all_data(data_dir):
	files = glob.glob(os.path.join(data_dir, "*.csv"))
	if not files:
		raise FileNotFoundError(f"No CSV files found in {data_dir}/")
	X_all, y_all = [], []
	for fp in files:
		df = pd.read_csv(fp)
		required = {AX_COL, AY_COL, AZ_COL, LABEL_COL}
		if required - set(df.columns):
			continue
		X, y = windowed_dataset(df, FS, WIN, HOP)
		X_all.append(X)
		y_all.append(y)
	return np.vstack(X_all), np.concatenate(y_all)

def get_example_windows(data_dir, win):
	rest_win = swallow_win = None
	for fp in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
		df = pd.read_csv(fp)
		if not {AX_COL, AY_COL, AZ_COL, LABEL_COL}.issubset(df.columns):
			continue
		ax = df[AX_COL].to_numpy()
		ay = df[AY_COL].to_numpy()
		az = df[AZ_COL].to_numpy()
		y = df[LABEL_COL].to_numpy()
		if rest_win is None: # find rest window
			for start in range(0, len(df) - win + 1, HOP):
				end = start + win
				if np.all(y[start:end] == 0):
					rest_win = (ax[start:end], ay[start:end], az[start:end])
					break

		if swallow_win is None: # find swallow window
			for start in range(0, len(df) - win + 1, HOP):
				end = start + win
				if np.all(y[start:end] == 1):
					swallow_win = (ax[start:end], ay[start:end], az[start:end])
					break

		if rest_win is not None and swallow_win is not None: # stop search once both are found
			return rest_win, swallow_win
	return rest_win, swallow_win

def plot_raw_signals(data_dir, win, fs):
	print("Generating Plot 1: Raw signals...")
	rest_win, swallow_win = get_example_windows(data_dir, win)
	if rest_win is None or swallow_win is None:
		print(" Not enough data for raw signal plot")
		return

	time_axis = np.arange(win) / fs # time as x-axis
	fig, axes = plt.subplots(3, 2, figsize=(14, 8)) # 3 rows for each axis 2 columns for swallow and rest
	fig.suptitle("Plot 1 - Raw Accelerometer Signal: Rest vs Swallow", fontsize=14, fontweight="bold")
	axis_labels = ["ax (g)", "ay (g)", "az (g)"]
	colours = ["steelblue", "tomato"] # blue for rest red for swallow
	titles = ["REST window", "SWALLOW window"]
	windows = [rest_win, swallow_win]

	for col, (win_data, title, colour) in enumerate(zip(windows, titles, colours)):
		for row, (signal, ylabel) in enumerate(zip(win_data, axis_labels)):
			ax = axes[row][col]
			ax.plot(time_axis, signal, color=colour, linewidth=0.8)
			ax.set_title(title, fontsize=11)
			ax.set_xlabel("Time(s)")
			ax.set_ylabel(ylabel)
			ax.grid(True, alpha=0.3)

	plt.tight_layout()
	path = os.path.join(PLOT_DIR, "plot1_raw_signals.png")
	plt.savefig(path, dpi=150)
	plt.close()
	print(f" Saved to {path}")

def plot_feature_distributions(X, y):
	print("Generating Plot 2: Feature distributions...")
	X_rest = X[y == 0] # split matrix into rest and swallow subsets
	X_swallow = X[y == 1]
	n_features = X.shape[1]
	n_cols = 4
	n_rows = int(np.ceil(n_features / n_cols))
	fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
	fig.suptitle("Plot 2 - Feature Distributions: Rest vs Swallow", fontsize=14, fontweight="bold")
	axes = axes.flatten() # flatten 2D array to 1D
	for i in range(n_features):
		ax = axes[i]
		ax.hist(X_rest[:,i], bins=30, alpha=0.6, color="steelblue", label="Rest", density=True)
		ax.hist(X_swallow[:,i], bins=30, alpha=0.6, color="tomato", label="Swallow", density=True)
		ax.set_title(FEATURE_NAMES[i], fontsize=8)
		ax.set_xlabel("Value")
		ax.set_ylabel("Density")
		ax.legend(fontsize=7)
		ax.grid(True, alpha=0.3)

	for j in range(n_features, len(axes)): # hide unused subplots
		axes[j].set_visible(False)

	plt.tight_layout()
	path = os.path.join(PLOT_DIR, "plot2_feature_distributions.png")
	plt.savefig(path, dpi=150)
	plt.close()
	print(f" Saved to {path}")

def plot_learning_and_loss(X, y):
	print("Generating Plot 3: Learning curve and loss curve...")

	train_sizes_frac = np.linspace(0.2, 1.0, 8)
	train_f1s = []
	val_f1s = []
	train_losses = []
	val_losses = []
	actual_sizes = []

	idx = np.random.permutation(len(y))
	X, y = X[idx], y[idx]
	split = int(0.8 * len(X))
	X_val, y_val = X[split:], y[split:]

	for frac in train_sizes_frac:
		n = max(int(frac * split), 10)
		X_tr = X[:n]
		y_tr = y[:n]

		if len(np.unique(y_tr)) < 2:
			continue

		clf = Pipeline([ # build same pipeline as training
			("scaler", StandardScaler()),
			("lr", LogisticRegression(max_iter=2000, class_weight="balanced"))
		])
		clf.fit(X_tr, y_tr)

		y_tr_pred = clf.predict(X_tr)
		y_tr_proba = clf.predict_proba(X_tr)
		train_f1s.append(f1_score(y_tr, y_tr_pred, zero_division=0))
		train_losses.append(log_loss(y_tr, y_tr_proba))

		y_val_pred = clf.predict(X_val)
		y_val_proba = clf.predict_proba(X_val)
		val_f1s.append(f1_score(y_val, y_val_pred, zero_division=0))
		val_losses.append(log_loss(y_val, y_val_proba))

		actual_sizes.append(n)

	if not actual_sizes:
		print(" Not enough data for learning curve")
		return


	fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
	fig.suptitle("Plot 3 - Learning Curve and Loss Curve", fontsize=14, fontweight="bold")

	ax1.plot(actual_sizes, train_f1s, "o-", color="steelblue", label="Training F1")
	ax1.plot(actual_sizes, val_f1s, "o-", color="tomato", label="Validation F1")
	ax1.set_title("Learning Curve (F1 Score)")
	ax1.set_xlabel("Number of training samples")
	ax1.set_ylabel("F1 Score")
	ax1.set_ylim(0, 1.05)
	ax1.legend()
	ax1.grid(True, alpha=0.3)

	ax2.plot(actual_sizes, train_losses, "o-", color="steelblue", label="Training Loss")
	ax2.plot(actual_sizes, val_losses, "o-", color="tomato", label="Validation Loss")
	ax2.set_title("Loss Curve (Log Loss)")
	ax2.set_xlabel("Number of training samples")
	ax2.set_ylabel("Log Loss")
	ax2.set_ylim(0, 1.05)
	ax2.legend()
	ax2.grid(True, alpha=0.3)

	plt.tight_layout()
	path = os.path.join(PLOT_DIR, "plot3_learning_loss_curves.png")
	plt.savefig(path, dpi=100)
	plt.close()
	print(f" Saved to {path}")


def main():
	print("Loading data...")
	X, y = load_all_data(DATA_DIR)
	print(f"Dataset: {X.shape[0]} windows, "
		f"{int((y==1).sum())} swallow, "
		f"{int((y==0).sum())} rset")
	plot_raw_signals(DATA_DIR, WIN, FS)
	plot_feature_distributions(X, y)
	plot_learning_and_loss(X, y)

	print("\nAll plots saved to the plots/ folder!")

if __name__ == "__main__":
	main()
