import sys
import mne as mne
import os
import numpy as np
import matplotlib.pyplot as plt
from mne.viz import plot_topomap
import pandas as pd


fname = r"filepath" #searches for the file
event_fname = r"filewithevent"

base = os.path.basename(fname)
subject = base[:4]
run = base[4:7]


run_conditions = {
    "R01": "baseline_open",
    "R02": "baseline_closed",
    "R03": "movement_fists",
    "R04": "movement_fists",
    "R05": "movement_feet",
    "R06": "movement_feet",
    "R07": "imagery_fists",
    "R08": "imagery_fists",
    "R09": "imagery_feet",
    "R10": "imagery_feet",
    "R11": "imagery_mixed",
    "R12": "imagery_mixed",
    "R13": "movement_mixed",
    "R14": "movement_mixed"
}







raw = mne.io.read_raw_edf(fname, preload = True) #loads the edf file
events,event_id = mne.events_from_annotations(raw)
id_to_label = {v: k for k, v in event_id.items()}






metadata = pd.DataFrame({
    "event_sample":events[:,0],
    "event_label":[id_to_label[e] for e in events[:,2]],
    "run": run,
    "subject": subject,
    "condition": run_conditions.get(run, "unknown")
})







print(metadata.head())
print(raw.info) #produces the edf file
print(events[:10])
print(event_id)
#raw.plot(block= True) #block makes the image stay open and not get instantly closed out









epochs = mne.Epochs(raw,events,event_id,tmin = 0, tmax = 4, baseline = None, preload = True, metadata= metadata)
rest_epochs = epochs[epochs.metadata['event_label'] == 'T0']
left_epochs = epochs[epochs.metadata['event_label'] == 'T1']
right_epochs = epochs[epochs.metadata['event_label'] == 'T2']



print(r"EPOCHS OVER HERE",epochs)


data = raw.get_data() # produces an index of EEG Voltage data, it takes the shape of (n_channels, n_samples), each row would be all voltages from one channel, wheras one column are all channels at one time point
times = raw.times # produces an index of timestamps of the EEG recording (160 samples per seconf for 61 seconds = 9760 total)
print(times)
print(data)
print("Bad channels before marking:", raw.info['bads']) #Python will know this is the list reffering to channel names marked as bad
raw.filter(l_freq=1, h_freq=40)
raw.plot(block= True)


#Amplitude/Voltage

mean_amplitude = data.mean(axis=1) # provides an average voltage across the entire timeframe for each channel
peak_to_peak = np.ptp(data,axis=1) # measures the range of voltage fluctuations across the entire time period ptp = maxV - MinV

print(mean_amplitude)
print(peak_to_peak)
print(raw.ch_names[0]) # shows which spefic channel i am viewing
print(times[1]) # shows which specific timestamp i am viewing

voltage  = data[0,1]
print(voltage)


#POWER DENSITY SPECTRUM
powerspectrum = raw.compute_psd() # This will generate a Power Density Spectrum
powerspectrum.plot() # This will plot the above
plt.show() # This will keep the above open without instantly closing




#PSD FOR INDIVIDUAL CHANNELS
psd_data = raw.compute_psd(fmin= 1, fmax = 40, n_fft =2028)
# psd_welch calculates how much power there is at each frequency for each channel, as for the variables, raw = EEG-data, fmin/fmax apply boundries to the Hz used, n_fft = 2048 is the length of the window/plot/image that will popup
# psd will become a 2D array [n_channels , n_frequencies] with power values for each channel at each frequency
# freqs will become a 1D array with the frequency values corresponding to psd
#Summary: that line of code calculates the PSD internally for each channel over the specified frequency range and retuns a PSD estimation object (NOT AN ARRAY YET)

psd, freqs = psd_data.get_data(return_freqs=True)
#This code pulls the numbers out of the "container" the previous line of code created and generates a psd array and a freqs array


#print("PSD SHAPE:", psd.shape)
#print("Frequency array:", freqs)

plt.plot(freqs,psd[14]) #To change channel, change number inside of the psd index
plt.xlabel('Frequency (Hz)')
plt.ylabel('Power (V²/Hz)')
plt.title(f'Power Spectral Density - {raw.ch_names[14]}')
plt.show()



#This code generates a sketch of the electrode placements on the individuals head
new_names = {ch: ch.rstrip('.').upper() for ch in raw.ch_names} # needed to reformat the names to match the ones in the spf
raw.rename_channels(new_names)
# Clean up channel names if needed
raw.rename_channels(lambda ch: ch.replace('EEG ', '').replace('-REF','').upper()) #NOT TO SURE WHAT THIS DOES

# Load the custom 2D montage
montage = mne.channels.read_custom_montage(r"C:\Users\angel\Documents\coding python\EEG_data\thegoodone.sfp") # Reads a custom electrode locations file from my PC and creates an MNE montage object which stores electrode names and their 3D Coordinated

# Apply to raw
raw.set_montage(montage, on_missing='ignore') #This code takes the raw EEG data fromt the EDF and attached eleectrode position information from the montage, so it links everything togethor (voltage data, channel names and their positions)

# Plot sensor layout in 2D
raw.plot_sensors(show_names=True, kind='topomap', block=True, sphere=0.14) # plots a 2d diagram of head and electrode positions.
#This plots a layout of electrodes 

#Frequency range of interest (E.g Alpha bands)

raw.set_eeg_reference('average')
raw.notch_filter(60)




psd_obj = raw.compute_psd(fmin=1, fmax=40, n_fft=2048)
psd_data, freqs = psd_obj.get_data(return_freqs=True)
alpha_idx = np.where((freqs >= 8) & (freqs <= 12))[0]
alpha_power = psd_data[:, alpha_idx].mean(axis=1)

plot_topomap(alpha_power, raw.info, sphere=0.14, cmap='RdBu_r', show=True)
plt.title("Alpha Power (8–12 Hz)")






#plt.show()





#Band powers:
def bandpower(psd_data, freqs, fmin, fmax):
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psd_data[:, idx].mean(axis=1)  # mean across freq range

# Example:
mu_power = bandpower(psd_data, freqs, 8, 13)   # alpha/mu band
beta_power  = bandpower(psd_data, freqs, 13, 30) 
alpha_power = bandpower(psd_data, freqs, 8, 12)

#MOTOR CORTEX ROI
roi_channels = ['C3','Cz','C4']
roi_idx = [raw.ch_names.index(ch) for ch in roi_channels if ch in raw.ch_names]

roi_channelsvc = ['O1','OZ', 'O2','PO7','PO3','POZ','PO4','PO8']
roi_idxvc = [raw.ch_names.index(ch) for ch in roi_channelsvc if ch in raw.ch_names]

mu_visual = mu_power[roi_idxvc].mean()
beta_visual = beta_power[roi_idxvc].mean()
alpha_visual = alpha_power[roi_idxvc].mean()


mu_motor = mu_power[roi_idx].mean()   # mu band over motor cortex
beta_motor = beta_power[roi_idx].mean()
alpha_motor = alpha_power[roi_idx].mean()

mu_motor_db = 10 * np.log10(mu_motor)
beta_motor_db = 10 * np.log10(beta_motor)
alpha_motor_db = 10 * np.log10(alpha_motor)
mu_visual_db = 10 * np.log10(mu_visual)
beta_visual_db = 10 * np.log10(beta_visual)
alpha_visual_db = 10 * np.log10(alpha_visual)



print("Calculation DATA BELOW")
print("Motor cortex mu (8–13 Hz):", mu_motor_db)
print("Motor cortex beta (13–30 Hz):", beta_motor_db) # these are absolute powers and inform you how much energy is in each band, averaged over motor cortex electrodes
print("Motor cortex alpha (8-12) Hz:", alpha_motor_db)
print("Visual cortex mu (8-13)Hz:", mu_visual_db)
print("Visual cortex beta (13-30)Hz:", beta_visual_db)
print("Visual cortex alpha (8-12)Hz:", alpha_visual_db)


#PSD is computed by squaring the amplitude of oscillations at each frequency (via Fourier transform or Welch’s method).
#Band power = average squared amplitude in a frequency band.
