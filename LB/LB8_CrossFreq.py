'''

submit_to_cluster -n 1 -q short.q -m 64G "python -u LB8_CrossFreq.py" --project MINDLAB2021_MEG-TempSeqAges

'''

import os
import json
import pickle
import traceback
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, hilbert
from mne_bids import BIDSPath, read_raw_bids

from src.config import PROJECT_PATH, OUT_PATH, TASK
from src.preproc import get_bads, set_reference, LB_event_fun

THETA_BAND = (4, 8)
HIGH_GAMMA_BAND = (55, 99)

FILTER_ORDER = 5

SFREQ = 600
NEW_SFREQ = 200

TMIN = -1.5
TMAX = 5

CROP = (-0.5, 4)
EDGE_MARGIN = 2.0

def bandpass(data, freq_band, sfreq, order=5):
    sos = butter(order,freq_band,btype="bandpass",fs=sfreq,output="sos")
    return sosfiltfilt(sos, data, axis=-1)

def load_continuous(subj,project_path=PROJECT_PATH,sfreq=SFREQ,segments_path=None):
    project_path = Path(project_path)
    bids_path = BIDSPath(subject=subj,task=TASK,root=project_path / "data/BIDS")
    elec_path = (project_path / f"misc/electrodes/{subj}_electrodes.csv")
    bads_path = (project_path / f"misc/bad_channels/{subj}_bad_channels.csv")
    bad_channels, white_channels, bad_segments = get_bads(subj,bads_path,elec_path,segments_path=segments_path)
    raw = read_raw_bids(bids_path)
    raw.pick_types(seeg=True, ecog=True)
    raw.load_data()

    if len(bad_segments["onsets"]) > 0:

        annotations = mne.Annotations(onset=bad_segments["onsets"],duration=bad_segments["duration"],description=bad_segments["description"])
        annotations.onset += raw.first_time
        raw.annotations.append(annotations.onset,annotations.duration,annotations.description)

    raw = set_reference(raw,bads=bad_channels,white=white_channels)

    raw.drop_channels(raw.info["bads"],on_missing="warn")
    ch_coord_df = pd.DataFrame({ch["ch_name"]: ch["loc"][:3]for ch in raw.info["chs"]}).T
    ch_coord_df.columns = ["x", "y", "z"]
    ch_coord_df[["x", "y", "z"]] *= 1000
    ch_coord_df["subj"] = subj
    raw.resample(sfreq=sfreq)
    raw.filter(l_freq=0.1,h_freq=None,skip_by_annotation=("edge", "bad"))
    line_freq = raw.info["line_freq"]

    if line_freq is not None and line_freq > 0:

        upper_freq = min(raw.info["lowpass"],raw.info["sfreq"] / 2)
        nfreqs = np.arange(line_freq,upper_freq,line_freq)
        if len(nfreqs) > 0:
            raw.notch_filter(freqs=nfreqs,skip_by_annotation=("edge", "bad"))
    return raw, ch_coord_df

def get_valid_segments(raw):
    sfreq = raw.info["sfreq"]
    valid = np.ones(raw.n_times, dtype=bool)
    boundaries = {0, raw.n_times}
    for annotation in raw.annotations:
        description = annotation["description"].lower()
        if not description.startswith(("bad", "edge")):
            continue
        onset = annotation["onset"] - raw.first_time
        start = int(np.floor(onset * sfreq))
        stop = int(np.ceil((onset + annotation["duration"]) * sfreq))
        start = np.clip(start, 0, raw.n_times)
        stop = np.clip(stop, 0, raw.n_times)
        boundaries.add(start)
        boundaries.add(stop)
        if stop > start:
            valid[start:stop] = False
    boundaries = sorted(boundaries)
    segments = []
    for start, stop in zip(boundaries[:-1],boundaries[1:]):
        if stop > start and valid[start:stop].all():
            segments.append((start, stop))

    return segments

def compute_crossfreq(raw,theta_band=THETA_BAND,gamma_band=HIGH_GAMMA_BAND,filter_order=FILTER_ORDER,edge_margin=EDGE_MARGIN,channel_batch=16):
    sfreq = raw.info["sfreq"]
    n_channels = len(raw.ch_names)
    n_times = raw.n_times
    margin = int(np.ceil(edge_margin * sfreq))
    
    theta_phase = np.full((n_channels, n_times),np.nan,dtype=np.float32)
    gamma_amp = np.full((n_channels, n_times),np.nan,dtype=np.float32)

    segments = get_valid_segments(raw)

    for start, stop in segments:
        # Skip segments that are too short
        if stop - start <= 2 * margin + 100:
            continue
        valid_start = start + margin
        valid_stop = stop - margin
        # Process channels in batches to limit memory usage
        for c0 in range(0, n_channels, channel_batch):
            c1 = min(c0 + channel_batch, n_channels)
            data = raw.get_data(picks=np.arange(c0, c1),start=start,stop=stop)

            theta_filtered = bandpass(data,theta_band,sfreq,order=filter_order)

            theta_analytic = hilbert(theta_filtered,axis=-1)
            phase = np.angle(theta_analytic)
            theta_phase[c0:c1,valid_start:valid_stop] = phase[:,margin:phase.shape[-1] - margin]
            del theta_filtered, theta_analytic, phase

            gamma_filtered = bandpass(data,gamma_band,sfreq,order=filter_order)
            gamma_analytic = hilbert(gamma_filtered,axis=-1)
            amplitude = np.abs(gamma_analytic)
            gamma_amp[c0:c1,valid_start:valid_stop] = amplitude[:,margin:amplitude.shape[-1] - margin]
            del gamma_filtered, gamma_analytic, amplitude
    
    return theta_phase, gamma_amp

def load_crossfreq(subj,event_ids=None,data_path=OUT_PATH + "/Data_crossfreq"):
    data_path = Path(data_path)

    with open(data_path / f"{subj}_theta_phase.p", "rb") as f:
        theta_phase = pickle.load(f)

    with open(data_path / f"{subj}_gamma_amp.p", "rb") as f:
        gamma_amp = pickle.load(f)

    with open(data_path / f"{subj}_info.json") as f:
        info = json.load(f)

    coords = pd.read_csv(data_path / f"{subj}_coords.csv",index_col=0)
    events = np.asarray( info["event_id"],dtype=int)
    times = np.asarray(info["time_epoch"])
    if event_ids is not None:
        mask = np.isin(events, event_ids)
        theta_phase = theta_phase[mask]
        gamma_amp = gamma_amp[mask]
        events = events[mask]

    return (theta_phase,gamma_amp,times,events,coords,info)

def epoch_crossfreq(raw,theta_phase,gamma_amp,tmin=TMIN,tmax=TMAX,crop=CROP,new_sfreq=NEW_SFREQ):
    sfreq = raw.info["sfreq"]
    events, event_id = mne.events_from_annotations(raw)
    events, event_id = LB_event_fun(events,event_id,sfreq=sfreq)
    epochs = mne.Epochs( raw,events,event_id=event_id,tmin=tmin,tmax=tmax,baseline=None,preload=False,reject=None,reject_by_annotation=True,on_missing="warn")
    epochs.drop_bad()

    if new_sfreq is None:
        new_sfreq = sfreq

    ratio = sfreq / new_sfreq

    if not np.isclose(ratio, round(ratio)):
        raise ValueError("Output sampling frequency must divide the original sampling frequency.")

    decim = int(round(ratio))

    if decim < 1:
        raise ValueError("Invalid output sampling frequency.")

    if crop is None: crop = (tmin, tmax)
    if crop[0] < tmin or crop[1] > tmax:
        raise ValueError("Crop must be inside epoch limits.")

    offsets = np.arange(int(round(crop[0] * sfreq)),int(round(crop[1] * sfreq)) + 1,decim)
    times = offsets / sfreq

    theta_epochs = []
    gamma_epochs = []

    retained_events = []
    retained_selection = []
    rejected_events = []

    for trial_idx, event in enumerate(epochs.events):
        event_sample = event[0] - raw.first_samp
        indices = event_sample + offsets

        if indices[0] < 0 or indices[-1] >= raw.n_times:
            rejected_events.append(event.tolist())
            continue

        phase = theta_phase[:, indices]
        amplitude = gamma_amp[:, indices]

        # Reject trials overlapping contaminated samples
        if not (np.isfinite(phase).all()and np.isfinite(amplitude).all()):
            rejected_events.append(event.tolist())
            continue

        theta_epochs.append(phase)
        gamma_epochs.append(amplitude)

        retained_events.append(event)
        retained_selection.append(epochs.selection[trial_idx])

    if len(retained_events) == 0:
        raise RuntimeError("No valid trials remain.")

    theta_epochs = np.stack(theta_epochs)
    gamma_epochs = np.stack(gamma_epochs)

    retained_events = np.asarray(retained_events)

    return {
        "theta_phase": theta_epochs,
        "gamma_amp": gamma_epochs,
        "events": retained_events,
        "event_id": event_id,
        "times": times,
        "sfreq": new_sfreq,
        "selection": retained_selection,
        "rejected_events": rejected_events
    }

def preproc_crossfreq(subj,project_path=PROJECT_PATH,out_path=OUT_PATH + "/Data_crossfreq",sfreq=SFREQ,new_sfreq=NEW_SFREQ,theta_band=THETA_BAND,gamma_band=HIGH_GAMMA_BAND,crop=CROP,edge_margin=EDGE_MARGIN,segments_path=None,overwrite=False):
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    phase_file = out_path / f"{subj}_theta_phase.p"
    amp_file = out_path / f"{subj}_gamma_amp.p"
    info_file = out_path / f"{subj}_info.json"
    coords_file = out_path / f"{subj}_coords.csv"

    output_files = [phase_file,amp_file, info_file,coords_file]
    if not overwrite and all(path.exists() for path in output_files):
        print(f"{subj}: already processed")
        return

    print(f"\nProcessing subject: {subj}")
    print("Loading and preprocessing continuous data")
    raw, coords = load_continuous(
        subj,
        project_path=project_path,
        sfreq=sfreq,
        segments_path=segments_path
    )

    print(f"Number of channels: {len(raw.ch_names)}")
    print("Computing continuous Hilbert transforms")

    theta_phase, gamma_amp = compute_crossfreq(
        raw,
        theta_band=theta_band,
        gamma_band=gamma_band,
        edge_margin=edge_margin
    )

    print("Epoching derived signals")

    results = epoch_crossfreq(
        raw,
        theta_phase,
        gamma_amp,
        crop=crop,
        new_sfreq=new_sfreq
    )

    del theta_phase, gamma_amp

    phase = results["theta_phase"]
    amplitude = results["gamma_amp"]

    events = results["events"]
    event_id = results["event_id"]


    assert phase.shape == amplitude.shape

    assert phase.shape[0] == len(events)
    assert phase.shape[1] == len(raw.ch_names)
    assert phase.shape[2] == len(results["times"])

    assert np.isfinite(phase).all()
    assert np.isfinite(amplitude).all()

    assert np.min(amplitude) >= 0
    assert np.max(np.abs(phase)) <= np.pi + 1e-6


    event_names = {value: key for key, value in event_id.items()}
    unique_events, counts = np.unique(events[:, 2],return_counts=True)

    info = {
        "subj": subj,
        "chnames": list(raw.ch_names),
        "time_epoch": results["times"].tolist(),
        "sfreq": float(results["sfreq"]),
        "original_sfreq": float(raw.info["sfreq"]),
        "theta_band": list(theta_band),
        "gamma_band": list(gamma_band),
        "filter_order": FILTER_ORDER,
        "edge_margin": edge_margin,
        "phase_unit": "radians",
        "amplitude_unit": "volts",
        "dimension_order": ["trials","channels","time"],
        "shape": list(phase.shape),
        "event_id": [str(e) for e in events[:, 2]],
        "event_mapping": event_id,
        "event_count": [[event_names[e], str(count)] for e, count in zip(unique_events, counts)],
        "events": events.tolist(),
        "selection": [int(i) for i in results["selection"]],
        "rejected_events": results["rejected_events"]
    }

    print("Saving outputs")

    with open(phase_file, "wb") as f:
        pickle.dump(phase, f)

    with open(amp_file, "wb") as f:
        pickle.dump(amplitude, f)

    coords.loc[raw.ch_names].to_csv(coords_file)

    with open(info_file, "w") as f:
        json.dump(info, f, indent=4)

    print(f"{subj}: completed")
    print(f"Output shape: {phase.shape}")

    return info

if __name__ == "__main__":
    subj_included = [file.replace('sub-', '') for file in os.listdir(PROJECT_PATH + '/data/BIDS') if file[:4] == 'sub-']
    failled =['COG023', 'LL10', 'CP41', 'LL23', 'CP40', 'COG022', 'LL30', 'LL15']

    for s in failled : 
        if s in subj_included :
            subj_included.remove(s)

    print("Subject imcluded: ", len(subj_included))
    for subj in subj_included:
        preproc_crossfreq(subj=subj,
                            new_sfreq=600,
                            out_path=OUT_PATH + "/Data_crossfreq_600Hz")