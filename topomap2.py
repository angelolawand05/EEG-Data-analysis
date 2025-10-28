import mne
import numpy as np
import matplotlib.pyplot as plt
from mne.viz import plot_topomap

# -----------------------------
# 1. Load EDF file
# -----------------------------
fname = r"filepath"
raw = mne.io.read_raw_edf(fname, preload=True)

# Clean channel names
raw.rename_channels(lambda ch: ch.replace('EEG ', '').replace('-REF','').upper())
new_names = {ch: ch.rstrip('.').upper() for ch in raw.ch_names} # needed to reformat the names to match the ones in the spf
raw.rename_channels(new_names)
# Apply montage (your electrode positions file)
montage = mne.channels.read_custom_montage(
    r"filepath")
raw.set_montage(montage, on_missing='ignore')

# Preprocessing
raw.set_eeg_reference('average')
raw.notch_filter(60)
raw.filter(1, 40)

# -----------------------------
# 2. Define events and epochs
# -----------------------------
events, event_id = mne.events_from_annotations(raw)

# Epoch around each event (4 seconds)
epochs = mne.Epochs(raw, events, event_id,
                    tmin=0, tmax=4,
                    baseline=None,
                    preload=True)

# Split into conditions
rest_epochs  = epochs['T0']   # Rest
left_epochs  = epochs['T1']   # Left movement/imagery
right_epochs = epochs['T2']   # Right movement/imagery

print(f"Rest epochs: {len(rest_epochs)}, Left: {len(left_epochs)}, Right: {len(right_epochs)}")

# -----------------------------
# 3. Compute Alpha ERD (8–13 Hz)
# -----------------------------
def compute_alpha_erd(task_epochs, rest_epochs, tmin=0.5, tmax=3.5):
    """Compute Alpha ERD (dB change task vs rest)."""
    # Crop to steady-state (ignore first 0.5s)
    task = task_epochs.copy().crop(tmin=tmin, tmax=tmax)
    rest = rest_epochs.copy().crop(tmin=tmin, tmax=tmax)

    # Compute PSDs
    psd_task = task.compute_psd(fmin=8, fmax=13, method='welch', verbose=False)
    psd_rest = rest.compute_psd(fmin=8, fmax=13, method='welch', verbose=False)

    # Average over epochs and freqs
    task_pow = psd_task.get_data().mean(axis=(0, 2))  # (n_channels,)
    rest_pow = psd_rest.get_data().mean(axis=(0, 2))

    # dB change (task vs rest)
    erd = 10 * np.log10(task_pow / rest_pow)
    return erd

alpha_erd_left  = compute_alpha_erd(left_epochs, rest_epochs)
alpha_erd_right = compute_alpha_erd(right_epochs, rest_epochs)

# -----------------------------
# 4. Plot Topomaps
# -----------------------------
def plot_erd_topomap(erd_vals, info, title):
    vmax = np.max(np.abs(erd_vals))
    vmin = -vmax
    fig, ax = plt.subplots()
    im, _ = plot_topomap(erd_vals, info, axes=ax, cmap='RdBu_r', show=False, sphere=0.14)
    im.set_clim(vmin, vmax)  # symmetric color scale
    ax.set_title(title)
    plt.colorbar(im, ax=ax, shrink=0.7)
    plt.show()

plot_erd_topomap(alpha_erd_left,  epochs.info, "Alpha ERD (Left vs Rest)")
plot_erd_topomap(alpha_erd_right, epochs.info, "Alpha ERD (Right vs Rest)")
