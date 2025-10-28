import sys
import mne as mne
import os
import numpy as np




fname = r"filepath" #searches for the file

raw = mne.io.read_raw_edf(fname, preload = True)

new_names = {ch: ch.rstrip('.').upper() for ch in raw.ch_names}
raw.rename_channels(new_names)


events, event_id = mne.events_from_annotations(raw)
epochs = mne.Epochs(raw, events, event_id={'rest': event_id['T0']},
                    tmin=-0.2, tmax=0.8, baseline=(None, 0),
                    picks='eeg', preload=True)

evoked_rest = epochs['rest'].average()
evoked_rest.plot(picks=['O1','Oz','O2'])









#channel_locations_path = r"C:\Users\angel\Documents\coding python\EEG_data\standard_10-10_64ch.sfp.txt"
#custom_montage = mne.channels.read_custom_montage(channel_locations_path)
#print(custom_montage.ch_names)
#print(raw.ch_names)

#raw.set_montage(custom_montage, on_missing = 'ignore')
#raw.plot_sensors(show_names = True, block = True)



