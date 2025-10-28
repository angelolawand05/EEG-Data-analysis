import sys
import mne as mne
import os
import numpy as np
import matplotlib.pyplot as plt
from mne.viz import plot_topomap

from mne.datasets import eegbci
import pandas as pd
from mne.preprocessing import ICA
from mne import Epochs,find_events
from collections import OrderedDict
import glob

b_path = r"filepath"
runs = [3 , 4, 7 ,8,11,12]
pathe = [os.path.join(b_path, f"S003R{run:02d}.edf") for run in runs]
raws = [mne.io.read_raw_edf(f, preload=True) for f in pathe]

raw = mne.concatenate_raws(raws)
raw.info['bads'] += ['C4..']
picks = mne.pick_types(raw.info, exclude='bads')
print(raw.info)
print(raw.info['chs'])

montage = mne.channels.make_standard_montage('standard_1020')
raw.rename_channels(mapping= lambda name: name.replace(".",""))
raw.set_montage(montage, match_case=False)
raw.interpolate_bads(reset_bads=True)

sampling_rate = raw.info['sfreq']
print("Sampling rate: " + str(sampling_rate))


raw.notch_filter(freqs = 60)
raw.filter(1,40,method ='iir')
raw.resample(sfreq = 120, npad = 'auto')

events,event_id = mne.events_from_annotations(raw)
print("Event IDs:", event_id)



conditions = OrderedDict()
if 'T0' in event_id:
    conditions['Rest'] = [event_id['T0']]
if 'T1' in event_id:
    conditions['LeftFist'] = [event_id['T1']]
if 'T2' in event_id:
    conditions['RightFist'] = [event_id['T2']]



epochs = mne.Epochs(raw, events, event_id=event_id,
                    tmin=-0.2, tmax=0.5,
                    baseline=(None, 0), preload=True)


evokeds = {cond: epochs[label].average() for cond, codes in conditions.items() for label in event_id if event_id[label] in codes}

mne.viz.plot_compare_evokeds(evokeds, picks='Cz',show_sensors=False)


num_components = 15
ica = ICA(n_components=num_components, method='fastica')
ica.fit(raw)


raw.plot_psd(tmin=0, tmax=60, fmin=1, fmax=40, average=True, spatial_colors=False)
fig = raw.plot(scalings= 'auto' , show = False)
fig.set_size_inches(15,10)
ica.plot_components()
plt.show()
ica.exclude = [7]
ica.plot_properties(raw, picks=range(num_components))
ica.plot_overlay(raw, exclude=[7])








# -------------------------
# Classification: T1 vs T2
# -------------------------

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedShuffleSplit, cross_val_score
from pyriemann.estimation import ERPCovariances, XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.classification import MDM
from mne.decoding import Vectorizer
from collections import OrderedDict
from sklearn.decomposition import PCA

# Filter epochs to only T1 and T2
epochs_t1_t2 = epochs['T1', 'T2']

# Extract data and labels
motor_chs = ['C3', 'Cz', 'C4', 'C1', 'C2'] #MOST RECENT CHANGE DONE 104 -105
picks = mne.pick_channels(epochs_t1_t2.ch_names, motor_chs)
X = epochs_t1_t2.get_data(picks=picks) * 1e6 
y = epochs_t1_t2.events[:, -1]    # event codes (integers from event_id)

print("Data shape (n_epochs, n_channels, n_times):", X.shape)
print("Unique labels:", np.unique(y))

# Define classifiers
clfs = OrderedDict()
clfs['Vect + LR'] = make_pipeline(Vectorizer(), StandardScaler(), LogisticRegression(max_iter=1000))
clfs['Vect + RegLDA'] = make_pipeline(Vectorizer(), StandardScaler(),PCA(n_components = 30) ,LDA(shrinkage='auto', solver='eigen'))
clfs['ERPCov + TS'] = make_pipeline(ERPCovariances(estimator='oas'), TangentSpace(), LogisticRegression(max_iter=1000))
clfs['ERPCov + MDM'] = make_pipeline(ERPCovariances(estimator='oas'), MDM())
clfs['XdawnCov + TS'] = make_pipeline(XdawnCovariances(estimator='lwf'), TangentSpace(), LogisticRegression(max_iter=1000))
clfs['XdawnCov + MDM'] = make_pipeline(XdawnCovariances(estimator='lwf'), MDM())

# Cross-validation
cv = StratifiedShuffleSplit(n_splits=20, test_size=0.25, random_state=42)
auc = []
methods = []
results = {}
for m in clfs:
    print(f"Running {m}...")
    try:
        res = cross_val_score(clfs[m], X, y, scoring='roc_auc', cv=cv, n_jobs=-1)
        results[m] = res
        auc.extend(res)
        methods.extend([m] * len(res))
        print(f"{m}: mean AUC = {np.mean(res):.3f} ± {np.std(res):.3f}")
    except Exception as e:
        print(f"Skipped {m} due to error: {e}")


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Put results into DataFrame
results_df = pd.DataFrame({'AUC': auc, 'Method': methods})

# Plot
plt.figure(figsize=(8,4))
sns.barplot(data=results_df, x='AUC', y='Method', errorbar='sd')
plt.xlim(0.4, 0.9)
plt.title("Classifier AUC comparison")
sns.despine()
plt.show()