import mne

# Path to your EDF file
fname = r"filepath"
raw = mne.io.read_raw_edf(fname, preload=True)

new_names = {ch: ch.rstrip('.').upper() for ch in raw.ch_names}
raw.rename_channels(new_names)
# Clean up channel names if needed
raw.rename_channels(lambda ch: ch.replace('EEG ', '').replace('-REF','').upper())

# Load the custom 2D montage
montage = mne.channels.read_custom_montage(r"sfp file location")

# Apply to raw
raw.set_montage(montage, on_missing='ignore')

# Plot sensor layout in 2D
raw.plot_sensors(show_names=True, kind='topomap', block=True)



