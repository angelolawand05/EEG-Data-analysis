import os
import mne
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from mne.viz import plot_topomap

# -----------------------------
# 1. FILE PATHS
# -----------------------------
fname = r"filepath"
event_fname = r"filepathevent"

base = os.path.basename(fname)
subject = base[:4]   # "S001"
run = base[4:7]      # "R14"

# Run conditions dictionary
run_conditions = {
    "R01": "baseline_open",
    "R02": "baseline_closed",
    "R03": "movement_fists",
    "R04": "imagery_fists",
    "R05": "movement_feet",
    "R06": "imagery_feet",
    "R07": "movement_fists",
    "R08": "imagery_fists",
    "R09": "movement_feet",
    "R10": "imagery_feet",
    "R11": "movement_mixed",
    "R12": "imagery_mixed",
    "R13": "movement_mixed",
    "R14": "imagery_mixed"
}

# -----------------------------
# 2. LOAD + PREPROCESS
# -----------------------------
raw = mne.io.read_raw_edf(fname, preload=True)

# Clean channel names
new_names = {ch: ch.rstrip('.').upper() for ch in raw.ch_names}
raw.rename_channels(new_names)

# If your names don’t have 'EEG ' or '-REF', comment this out
raw.rename_channels(lambda ch: ch.replace('EEG ', '').replace('-REF','').upper())

# Montage
montage = mne.channels.read_custom_montage(
    r"filepath")
raw.set_montage(montage, on_missing='ignore')

# Reference + filters
raw.set_eeg_reference('average')
raw.notch_filter(60)
raw.filter(l_freq=1, h_freq=40)

print(raw.info)

# -----------------------------
# 3. EVENTS + METADATA
# -----------------------------
events, event_id = mne.events_from_annotations(raw)
id_to_label = {v: k for k, v in event_id.items()}

metadata = pd.DataFrame({
    "event_sample": events[:, 0],
    "event_label": [id_to_label[e] for e in events[:, 2]],
    "run": run,
    "subject": subject,
    "condition": run_conditions.get(run, "unknown")
})
print(metadata.head())

# -----------------------------
# 4. EPOCHS
# -----------------------------
epochs = mne.Epochs(raw, events, event_id,
                    tmin=0, tmax=4,
                    baseline=None,
                    preload=True,
                    detrend=1,
                    metadata=metadata)

# Crop to steady-state period (skip 0.5 s cue onset)
epochs = epochs.crop(tmin=0.5, tmax=3.5)

# Split by event type
rest_epochs  = epochs[epochs.metadata['event_label'] == 'T0']
left_epochs  = epochs[epochs.metadata['event_label'] == 'T1']
right_epochs = epochs[epochs.metadata['event_label'] == 'T2']

print(epochs)

# -----------------------------
# 5. PSD AND TOPOGRAPHS (dB vs rest)
# -----------------------------
def cond_band_power(epochs_obj, fmin=8, fmax=12):
    """Return mean band power per channel across epochs."""
    if len(epochs_obj) == 0:
        return None
    psd = epochs_obj.compute_psd(method='welch', fmin=fmin, fmax=fmax,
                                 verbose=False)
    data, freqs = psd.get_data(return_freqs=True)   # (n_epochs, n_channels, n_freqs)
    return data.mean(axis=(0, 2))                   # average over epochs+freqs

rest_pow  = cond_band_power(rest_epochs)
left_pow  = cond_band_power(left_epochs)
right_pow = cond_band_power(right_epochs)

def db_change(task, base):
    return 10 * np.log10(task / base)

maps = {}
if rest_pow is not None and left_pow is not None:
    maps['T1 - T0'] = db_change(left_pow, rest_pow)
if rest_pow is not None and right_pow is not None:
    maps['T2 - T0'] = db_change(right_pow, rest_pow)

# Plot with symmetric color scale
if maps:
    all_vals = np.concatenate([v for v in maps.values()])
    vmax = np.percentile(np.abs(all_vals), 95)
    vmin = -vmax
    for title, vals in maps.items():
        fig, ax = plt.subplots()
        plot_topomap(vals,epochs.info,axes = ax,cmap='RdBu_r', sphere = 0.14) #, show = False, outlines = 'head', res= 64, scalings= dict(eeg=1),image_interp='bilinear',extrapolate ='head',cnorm = None)
        ax.set_title(f"{title} — Alpha (8–12 Hz) dB vs rest")
        plt.show()
        im.set_clim(vmin,vmax)
        plt.colorbar(im,ax=ax)
        plt.show()
else:
    print("Not enough events for task–rest maps.")

# -----------------------------
# 6. ROI BAND POWER CALCULATIONS
# -----------------------------
# Compute across whole run as before
psd_obj = raw.compute_psd(method='welch', fmin=1, fmax=40, n_fft=2048)
psd_data, freqs = psd_obj.get_data(return_freqs=True)

def bandpower(psd_data, freqs, fmin, fmax):
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psd_data[:, idx].mean(axis=1)

mu_power    = bandpower(psd_data, freqs, 8, 13)
beta_power  = bandpower(psd_data, freqs, 13, 30)
alpha_power = bandpower(psd_data, freqs, 8, 12)

# Motor ROI
roi_motor = ['C3','CZ','C4']
roi_idx = [raw.ch_names.index(ch) for ch in roi_motor if ch in raw.ch_names]

# Visual ROI
roi_visual = ['O1','OZ','O2','PO7','PO3','POZ','PO4','PO8']
roi_idxv = [raw.ch_names.index(ch) for ch in roi_visual if ch in raw.ch_names]

mu_motor   = mu_power[roi_idx].mean()
beta_motor = beta_power[roi_idx].mean()
alpha_motor= alpha_power[roi_idx].mean()

mu_visual   = mu_power[roi_idxv].mean()
beta_visual = beta_power[roi_idxv].mean()
alpha_visual= alpha_power[roi_idxv].mean()

print("\n--- ROI Band Powers (dB) ---")
print("Motor mu:",   10*np.log10(mu_motor))
print("Motor beta:", 10*np.log10(beta_motor))
print("Motor alpha:",10*np.log10(alpha_motor))
print("Visual mu:",   10*np.log10(mu_visual))
print("Visual beta:", 10*np.log10(beta_visual))
print("Visual alpha:",10*np.log10(alpha_visual))
