import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import os
from scipy.stats import mannwhitneyu, wilcoxon, linregress
import glob
import pandas as pd
import seaborn as sns
import sys
from scipy.ndimage import gaussian_filter1d
from openpyxl import Workbook
import re
sys.path.append("./src")

import visualpipe.post_analysis.utils as utils
import dog_size_tuning as dog

# --------------------- Data loading and selection ----------------------------- #

def load_session_data(session_path):
    validity, trials, stimuli_df = utils.load_data_session(session_path)

    # Rename looming protocol if needed
    stimuli_df['name'] = stimuli_df['name'].replace('looming-stim', 'looming-stim-log-1.0')
    if 'looming-stim' in validity:
        validity['looming-stim-log-1.0'] = validity.pop('looming-stim')

    stimuli_df['name'] = stimuli_df['name'].replace('center-1.0', 'center-20-1.0')
    if 'center-1.0' in validity:
        validity['center-20-1.0'] = validity.pop('center-1.0')
    
    stimuli_df['name'] = stimuli_df['name'].replace('center-0.2', 'center-20-0.25')
    if 'center-0.2' in validity:
        validity['center-20-0.25'] = validity.pop('center-0.2')

    stimuli_df['name'] = stimuli_df['name'].replace('center', 'center-20-1.0')
    if 'center' in validity:
        validity['center-20-1.0'] = validity.pop('center')

    stimuli_df['name'] = stimuli_df['name'].replace('center-surround-cross', 'center-surround_high_contrast-cross-20.0-1.0')
    if 'center-surround-cross' in validity:
        validity['center-surround_high_contrast-cross-20.0-1.0'] = validity.pop('center-surround-cross')
    
    stimuli_df['name'] = stimuli_df['name'].replace('center-surround_high_contrast-cross', 'center-surround_high_contrast-cross-20.0-1.0')
    if 'center-surround-high-contrast-cross' in validity:
        validity['center-surround_high_contrast-cross-20.0-1.0'] = validity.pop('center-surround_high_contrast-cross')

    stimuli_df['name'] = stimuli_df['name'].replace('center-surround_low_contrast-iso', 'center-surround_low_contrast-iso-0.25')
    if 'center-surround_low_contrast-iso' in validity:
        validity['center-surround_low_contrast-iso-0.25'] = validity.pop('center-surround_low_contrast-iso')

    stimuli_df['name'] = stimuli_df['name'].replace('center-surround_low_contrast-cross', 'center-surround_low_contrast-cross-20.0-0.25')
    if 'center-surround_low_contrast-cross' in validity:
        validity['center-surround_low_contrast-cross-20.0-0.25'] = validity.pop('center-surround_low_contrast-cross')

    stimuli_df['name'] = stimuli_df['name'].replace('center-surround-iso', 'center-surround_high_contrast-iso-1.0')
    if 'center-surround-iso' in validity:
        validity['center-surround_high_contrast-iso-1.0'] = validity.pop('center-surround-iso')

    stimuli_df['name'] = stimuli_df['name'].replace('center-surround_high_contrast-iso', 'center-surround_high_contrast-iso-1.0')
    if 'center-surround_high_contrast-iso' in validity:
        validity['center-surround_high_contrast-iso-1.0'] = validity.pop('center-surround_high_contrast-iso')

    stimuli_df['name'] = stimuli_df['name'].replace('surround-iso_ctrl', 'surround-iso_ctrl-20-1.0')
    if 'surround-iso_ctrl' in validity:
        validity['surround-iso_ctrl-20-1.0'] = validity.pop('surround-iso_ctrl')
    
    stimuli_df['name'] = stimuli_df['name'].replace('surround-iso_ctrl-1.0', 'surround-iso_ctrl-20-1.0')
    if 'surround-iso_ctrl-1.0' in validity:
        validity['surround-iso_ctrl-20-1.0'] = validity.pop('surround-iso_ctrl-1.0')

    stimuli_df['name'] = stimuli_df['name'].replace('surround-cross_ctrl-1.0', 'surround-cross_ctrl-20-1.0')
    if 'surround-cross_ctrl-1.0' in validity:
        validity['surround-cross_ctrl-20-1.0'] = validity.pop('surround-cross_ctrl-1.0')

    stimuli_df['name'] = stimuli_df['name'].replace('surround-cross_ctrl', 'surround-cross_ctrl-20-1.0')
    if 'surround-cross_ctrl' in validity:
        validity['surround-cross_ctrl-20-1.0'] = validity.pop('surround-cross_ctrl')

    return validity, trials, stimuli_df

def get_period_names(attr):
    if attr == 'dFoF0-baseline':
        period_names = ['norm_averaged_baselines', 'norm_trial_averaged_ca_trace', 'norm_post_trial_averaged_ca_trace']
        trial_periods = ['pre_trial_fluorescence', 'trial_fluorescence', 'post_trial_fluorescence']
    elif attr == 'z_scores':
        period_names = ['pre_trial_averaged_zscores', 'trial_averaged_zscores', 'post_trial_averaged_zscores']
        trial_periods = ['pre_trial_zscores', 'trial_zscores', 'post_trial_zscores']
    else:
        raise ValueError(f"Unknown attribute: {attr}")
    return period_names, trial_periods

def parse_size_contrast(protocol_name):
    """
    Extract size (deg) and contrast (0-1) from protocol string.
    Example: 'size-tuning-contrast-log-20-0.22' -> (20, 0.22)
    """
    m = re.search(r'size-tuning-contrast-log-(\d+)-([\d\.]+)', protocol_name)
    if m:
        size = float(m.group(1))
        contrast = float(m.group(2))
        return size, contrast
    else:
        raise ValueError(f"Cannot parse size/contrast from {protocol_name}")


def get_valid_neurons(validity, protocol_groups, selection_method='any', group_name='looming'):
    """
    Select responsive neurons using a single input format: 
    protocol_groups = {group_name: [list of protocols], ...}
    
    selection_method:
        'any'  -> neurons responsive to at least one protocol in any group
        'only' -> neurons exclusive to a specific group (provide group_name)
        'and'  -> neurons shared between groups
    """
    if selection_method not in ('any', 'only', 'and'):
        raise ValueError("selection_method must be 'any', 'only', or 'and'.")
    
    if (selection_method == 'only' or selection_method == 'any') and group_name is None:
        raise ValueError("For 'only' and 'any', you must provide group_name.")

    exclusives, intersections, total_union = populations_overlap(validity, protocol_groups)

    if selection_method == 'any':
        return np.array(list(total_union))
    elif selection_method == 'only':
        if group_name not in protocol_groups:
            raise ValueError(f"'{group_name}' not in protocol_groups.")
        return np.array(list(exclusives[group_name]))
    elif selection_method == 'and':
        all_intersections = set().union(*intersections.values())
        return np.array(list(all_intersections))

def populations_overlap(validity, protocol_groups):
    group_neurons = {}
    for group_name, protocols in protocol_groups.items():
        combined = set()
        for prot in protocols:
            print(prot)
            if prot in validity:
                data = validity[prot]
                valid_neurons = set(np.where(data[:, 0] == 1)[0]) # change to -1 if you want negatively responsive neurons
                combined |= valid_neurons
            else:
                print(f"{prot} does not exist in validity file.")
        group_neurons[group_name] = combined

    group_names = list(group_neurons.keys())
    exclusives = {}
    intersections = {}

    # Compute exclusives
    for g_name in group_names:
        other_sets = [group_neurons[other] for other in group_names if other != g_name]
        only_g = group_neurons[g_name] - set().union(*other_sets)
        exclusives[g_name] = only_g

    # Compute pairwise intersections
    for i in range(len(group_names)):
        for j in range(i + 1, len(group_names)):
            g_i = group_names[i]
            g_j = group_names[j]
            overlap = group_neurons[g_i] & group_neurons[g_j]
            key = f"{g_i} & {g_j}"
            intersections[key] = overlap

    total_union = set().union(*group_neurons.values())
    return exclusives, intersections, total_union


def get_centered_neurons(stimuli_df, neurons_list, trials, attr, plot, direction = 'max', frame_rate = 30):
    """
    Function to get the indices of neurons that have their maximal response in the center stimulus.
    """
    stimuli = [
        'quick-spatial-mapping-up-left', 'quick-spatial-mapping-up', 
        'quick-spatial-mapping-up-right', 'quick-spatial-mapping-left',
        'quick-spatial-mapping-center', 'quick-spatial-mapping-right',
        'quick-spatial-mapping-down-left', 'quick-spatial-mapping-down',
        'quick-spatial-mapping-down-right'
    ]
    period_names, _ = get_period_names(attr)
           
    if not all(stim in stimuli_df['name'].values for stim in stimuli):
        missing = [stim for stim in stimuli if stim not in stimuli_df['name'].values]
        raise ValueError(f"Missing stimuli for selecting centered neurons in this session: {missing}")
    
    centered_neurons = []
    not_centered = []
    for neuron in neurons_list:  # Iterate over all neurons
        """
        #### TEST ####
        stimulus = 'quick-spatial-mapping-center'
        stim_idx = stimuli_df[stimuli_df.name == stimulus].index[0]
        if np.trapezoid(trials[period_names[1]][stim_idx][neuron, :], dx=1/frame_rate) < 5:
            not_centered.append(neuron)
        ##############
        else:"""
        magnitudes_neuron = {stimulus: [] for stimulus in stimuli}
        # build magnitude dictionary for the mapping stimuli
        for stimulus in stimuli:
            stimulus_id = stimuli_df[stimuli_df.name == stimulus].index[0]
            trial_neuron = trials[period_names[1]][stimulus_id][neuron, int(frame_rate*0.5):]  # Exclude first 0.5s
            magnitudes_neuron[stimulus] = np.mean(trial_neuron)
        # Find the stimulus with max response
        if direction == 'max':
            max_stimulus = max(magnitudes_neuron, key=magnitudes_neuron.get)
        elif direction == 'min':
            max_stimulus = min(magnitudes_neuron, key=magnitudes_neuron.get)
        if max_stimulus == 'quick-spatial-mapping-center':
            centered_neurons.append(neuron)
        else:
            not_centered.append(neuron)
    proportion_centered = 100*len(centered_neurons)/trials[period_names[1]][0].shape[0]
    print(centered_neurons)
    if plot and len(centered_neurons)!=0:
        def plot_for_neurons(neurons, title):
            fig, axes = plt.subplots(3, 3, figsize=(15, 12))
            axes = axes.flatten()
            # First, collect all traces to find global min/max
            all_avg_traces = []
            for stim in stimuli:
                stim_id = stimuli_df[stimuli_df.name == stim].index[0]
                traces = np.concatenate([trials[period][stim_id][neurons, :] for period in period_names], axis = 1)
                avg_trace = np.mean(traces, axis=0)
                all_avg_traces.append(avg_trace)
            time = np.linspace(0, len(all_avg_traces[0]), len(all_avg_traces[0])) / frame_rate - 1
            # Determine global min and max
            global_min = min([trace.min() for trace in all_avg_traces])
            global_max = max([trace.max() for trace in all_avg_traces])

            # Plot each stimulus
            for i, stim in enumerate(stimuli):   
                axes[i].plot(time, all_avg_traces[i])
                axes[i].set_title(stim.replace('quick-spatial-mapping-', ''))
                axes[i].set_xlabel('Time (s)')
                axes[i].set_xticks(np.arange(-1, time[-1] + 1, 1))
                axes[i].set_ylabel('Average dF/F0 - baseline')
                axes[i].set_ylim(global_min, global_max)  # same scale for all subplots

                # Add % text to center plot only
                if stim == 'quick-spatial-mapping-center':
                    axes[i].text(
                        0.95, 0.95,  # x, y in axes fraction coordinates
                        f'{proportion_centered:.1f}%\nCentered', 
                        transform=axes[i].transAxes,
                        fontsize=9,
                        fontweight='bold',
                        ha='right', 
                        va='top',
                        color='red'
                    )

            plt.suptitle(title, fontsize=16)
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            fig.savefig(
                os.path.join(save_path, f"{title.replace(' ', '_').lower()}.svg"),
                bbox_inches='tight'
            )
            plt.show()

        # Plot centered neurons
        if len(centered_neurons) > 0:
            plot_for_neurons(centered_neurons, 'Centered Neurons')

        # Plot not centered neurons
        if len(not_centered) > 0:
            plot_for_neurons(not_centered, 'Not Centered Neurons')
    return centered_neurons, not_centered

def select_neurons(red_path, validity, valid_sub_protocols, selection_method, group_name,
                   get_centered, stimuli_df, trials, period_names, attr, plot, direction):
    valid_neurons = get_valid_neurons(validity, valid_sub_protocols,
                                      selection_method=selection_method,
                                      group_name=group_name)
    
    # Convert to 1D int array
    if isinstance(valid_neurons, set):
        valid_neurons = np.array(list(valid_neurons), dtype=int)
    else:
        valid_neurons = np.atleast_1d(valid_neurons).astype(int)
    if red_path is not None:
        red_neurons = np.load(red_path)
        valid_neurons = np.intersect1d(valid_neurons, red_neurons)

    if get_centered:
        centered_neurons, non_centered = get_centered_neurons(stimuli_df, valid_neurons, trials,
                                                             attr, plot, direction, frame_rate=30)
        valid_neurons = centered_neurons

    if red_path is not None:
        proportion = 100 * len(valid_neurons) / len(red_neurons)
    else:
        proportion = 100 * len(valid_neurons) / trials[period_names[1]][0].shape[0]
    return valid_neurons, proportion

def normalize_magnitudes(groups_id, sub_protocols, magnitudes_groups,
                         norm_protocols=['center-20-1.0']):

    normalized_magnitudes = []

    for group in range(len(groups_id)):

        normalized_magnitudes_group = {}
        magnitudes = magnitudes_groups[group]  # dict: protocol → array(neurons)

        # Collect per-neuron norm arrays
        norm_arrays = []
        for norm_protocol in norm_protocols:
            if norm_protocol not in sub_protocols:
                raise ValueError(
                    f"Normalization protocol '{norm_protocol}' not found in sub_protocols."
                )
            norm_arrays.append(magnitudes[norm_protocol])

        # norm_arrays: list of arrays (n_neurons,)
        # stack → shape (n_norm_protocols, n_neurons)
        norm_stack = np.vstack(norm_arrays)

        # Per-neuron max across normalization protocols
        # shape: (n_neurons,)
        norm_values = np.max(norm_stack, axis=0)

        # Avoid division by zero
        norm_values[norm_values == 0] = np.nan

        # Normalize each protocol per neuron
        for protocol in sub_protocols:
            normalized_magnitudes_group[protocol] = (
                magnitudes[protocol] / norm_values
            )

        normalized_magnitudes.append(normalized_magnitudes_group)

    return normalized_magnitudes

def reshape_mag_per_session(mag_per_session, sub_protocols, groups_id):
    """
    Convert flat mag_per_session into neuron x contrast x size arrays per session,
    normalizing each neuron to its maximum response across all contrasts and sizes.

    Returns:
        reshaped[group_name][session_idx] = array of shape n_neurons x n_contrasts x n_sizes (normalized)
        contrasts = sorted list of unique contrasts
        sizes = sorted list of unique sizes
    """
    # Extract unique sizes and contrasts
    sizes, contrasts = [], []
    for proto in sub_protocols:
        s, c = parse_size_contrast(proto)
        sizes.append(s)
        contrasts.append(c)
    sizes = np.unique(sizes)
    contrasts = np.unique(contrasts)

    reshaped = {group: [] for group in groups_id}
    for group in groups_id:
        group_idx = groups_id[group]
        n_sessions = len(mag_per_session[group_idx][sub_protocols[0]])

        for session_idx in range(n_sessions):
            n_neurons = len(mag_per_session[group_idx][sub_protocols[0]][session_idx])
            array_session = np.zeros((n_neurons, len(contrasts), len(sizes)))

            # Fill the array
            for proto in sub_protocols:
                s, c = parse_size_contrast(proto)
                size_idx = np.where(sizes == s)[0][0]
                contrast_idx = np.where(contrasts == c)[0][0]
                array_session[:, contrast_idx, size_idx] = mag_per_session[group_idx][proto][session_idx]

            # --- Normalize each neuron to its maximum response ---
            max_per_neuron = array_session.max(axis=(1, 2), keepdims=True)
            max_per_neuron[max_per_neuron == 0] = 1  # avoid division by zero
            array_session /= max_per_neuron

            reshaped[group].append(array_session)

    return reshaped, contrasts, sizes


def export_pref_pct_to_excel(pref_contrast_pct, pref_size_pct, contrasts, sizes, group_id, save_path):
    """
    Export preferred contrast and size percentages to a single Excel file per group,
    with two sheets: 'Contrast' and 'Size'.
    
    Arguments:
        pref_contrast_pct: dict[group][contrast][session_idx] = percentage
        pref_size_pct: dict[group][size][session_idx] = percentage
        contrasts: list of contrast values
        sizes: list of size values
        group_names: list of groups to export (e.g., ['WT', 'KO'])
        save_path: folder to save Excel files
    """
    os.makedirs(save_path, exist_ok=True)

    for group in groups_id.keys():
        # Preferred contrast sheet
        contrast_dict = {f'Contrast_{c}': pref_contrast_pct[group][c] for c in contrasts}
        df_contrast = pd.DataFrame(contrast_dict)

        # Preferred size sheet
        size_dict = {f'Size_{s}': pref_size_pct[group][s] for s in sizes}
        df_size = pd.DataFrame(size_dict)

        # Excel writer with two sheets
        excel_file = os.path.join(save_path, f'preferred_pct_{group}.xlsx')
        with pd.ExcelWriter(excel_file, engine='openpyxl') as writer:
            df_contrast.to_excel(writer, sheet_name='Contrast', index=False)
            df_size.to_excel(writer, sheet_name='Size', index=False)

        print(f"Saved preferred percentages Excel (two sheets) for {group}: {excel_file}")



# --------------------- Compute variables ----------------------------- #

def compute_magnitude(frame_rate, trace, magnitude_method = 'mean'):
    if magnitude_method == 'mean':
        trace = trace[:,int(0.5*frame_rate):]
        magnitudes = np.mean(trace, axis=1)

    elif magnitude_method == 'peak':
        magnitudes = np.max(trace, axis=1)

    elif magnitude_method == 'filtered_peak':
        trace = gaussian_filter1d(trace, sigma=1, axis=1)
        magnitudes = np.max(trace, axis=1)

    elif magnitude_method == 'auc':
        magnitudes = np.trapezoid(trace, axis=1, dx=1/frame_rate)
    else:
        raise('You need to use an available amplitude calculation method: mean, peak, filtered_peak, auc')
    
    return magnitudes



def compute_cmi(magnitude, protocol_cross='center-surround-cross', protocol_iso='center-surround-iso'):
    """Compute the CMI (Center Magnitude Index) for the specified protocols.
    
    Args:
        magnitude (dict): Dictionary containing the magnitude of responses for each protocol.
        stimuli_df (pd.DataFrame): DataFrame containing the visual stimuli information.
        protocol_cross (str): Name of the cross protocol.
        protocol_iso (str): Name of the iso protocol.
    
    Returns:
        float: The computed CMI value.
    """
    
    if protocol_cross not in magnitude.keys():
        raise ValueError(f"Protocol '{protocol_cross}' is not in the magnitude keys: {magnitude.keys()}")
    if protocol_iso not in magnitude.keys():
        raise ValueError(f"Protocol '{protocol_iso}' is not in the magnitude keys: {magnitude.keys()}")
        
    cmi = (magnitude[protocol_cross] - magnitude[protocol_iso]) / (np.abs(magnitude[protocol_cross]) + np.abs(magnitude[protocol_iso]))
        
    return cmi

def compute_suppression(magnitude, protocol_center = 'center', protocol_surround='center-surround-iso'):
    """Compute the suppression index for the specified protocols.
    
    Args:
        magnitude (dict): Dictionary containing the magnitude of responses for each protocol.
        protocol_cross (str): Name of the cross protocol.
        protocol_iso (str): Name of the iso protocol.
    
    Returns:
        float: The computed suppression index value.
    """

    suppression = []
    if protocol_surround not in magnitude.keys():
        print(f"Protocol '{protocol_surround}' is not in the magnitude keys: {magnitude.keys()}")
    elif protocol_center not in magnitude.keys():
        print(f"Protocol {protocol_center} is not in the magnitude keys: {magnitude.keys()}")
        
    else:
        suppression = 1 - magnitude[protocol_surround] / magnitude[protocol_center]

    return suppression

def compute_ITI(magnitude, center = 'center-20-1.0', inverse = 'surround-iso_ctrl-20-1.0', full_field = 'center-surround_high_contrast-iso-1.0'):

    ITI = []
    if center not in magnitude.keys():
        print(f"Protocol '{center}' is not in the magnitude keys: {magnitude.keys()}")
    elif inverse not in magnitude.keys():
        print(f"Protocol '{inverse}' is not in the magnitude keys: {magnitude.keys()}")
    elif full_field not in magnitude.keys():
        print(f"Protocol '{full_field}' is not in the magnitude keys: {magnitude.keys()}")

    else:
        ITI = 0.5 + (magnitude[inverse] - magnitude[center]) / (2*((magnitude[center]-magnitude[full_field])+(magnitude[inverse] - magnitude [full_field])))
    return ITI

def preferred_contrast(groups_id, mag_per_session, sub_protocols):
    """
    Calculate, for each group and protocol, the percentage of neurons that prefer that protocol per session.
    
    Returns:
        preferred_contrasts_grouped[group][protocol] = list of percentages across sessions
    """
    preferred_contrasts_grouped = {group: {contrast: [] for contrast in sub_protocols} for group in groups_id.keys()}
    for group in groups_id.keys():
        group_idx = groups_id[group]
        group_sessions = mag_per_session[group_idx]
        n_sessions = len(group_sessions[sub_protocols[0]])

        for session_idx in range(n_sessions):
            # Initialize counter for each protocol
            preferred_counts = {contrast: 0 for contrast in sub_protocols}

            # neuron_mags: n_neurons x n_protocols
            neuron_mags = np.array([group_sessions[protocol][session_idx] for protocol in sub_protocols]).T
            neurons = neuron_mags.shape[0]
            print(neurons)

            # Count preferred protocol per neuron
            for neuron in range(neurons):
                magnitudes = neuron_mags[neuron]
                preferred_contrast = sub_protocols[np.argmax(magnitudes)]
                preferred_counts[preferred_contrast] += 1

            # Convert counts to percentages and store
            for contrast in sub_protocols:
                pct = 100 * preferred_counts[contrast] / neurons if neurons > 0 else 0
                preferred_contrasts_grouped[group][contrast].append(pct)

    return preferred_contrasts_grouped

def preferred_contrast_size_ssi(reshaped, contrasts, sizes):
    """
    Calculate preferred contrast, preferred size, percentage of neurons preferring each contrast and size,
    surround suppression index (SSI) per neuron at its preferred contrast, and SSI per neuron for each contrast.

    Returns:
        preferred_contrast[group] = concatenated array of preferred contrasts across all sessions
        preferred_size[group] = concatenated array of preferred sizes across all sessions
        preferred_contrast_pct[group][contrast] = % neurons preferring each contrast per session
        preferred_size_pct[group][size] = % neurons preferring each size per session
        ssi[group] = concatenated array of SSI per neuron at preferred contrast
        ssi_all_contrasts[group] = concatenated array (n_neurons x n_contrasts) of SSI per neuron for each contrast
    """
    preferred_contrast = {}
    preferred_size = {}
    preferred_contrast_pct = {}
    preferred_size_pct = {}
    ssi_pref = {}
    ssi_all_contrasts = {}

    for group in reshaped.keys():
        pref_c_list = []
        pref_s_list = []
        ssi_list = []
        ssi_all_c_list = []
        preferred_contrast_pct[group] = {c: [] for c in contrasts}
        preferred_size_pct[group] = {s: [] for s in sizes}

        for session_array in reshaped[group]:
            n_neurons = session_array.shape[0]
            n_contrasts = session_array.shape[1]
            pref_c_neurons = []
            pref_s_neurons = []
            ssi_neurons = []
            ssi_all_neurons = np.zeros((n_neurons, n_contrasts))
            contrast_counts = {c: 0 for c in contrasts}
            size_counts = {s: 0 for s in sizes}

            for neuron in range(n_neurons):
                mags = session_array[neuron]  # n_contrasts x n_sizes

                # Preferred contrast
                avg_across_sizes = mags.mean(axis=1)
                contrast_idx = np.argmax(avg_across_sizes)
                pref_c = contrasts[contrast_idx]
                pref_c_neurons.append(pref_c)
                contrast_counts[pref_c] += 1

                # Preferred size at preferred contrast
                size_idx = np.argmax(mags[contrast_idx])
                pref_s = sizes[size_idx]
                pref_s_neurons.append(pref_s)
                size_counts[pref_s] += 1

                # SSI at preferred contrast
                R_max = mags[contrast_idx].max()
                R_at_max_size = mags[contrast_idx, -2:].mean()
                ssi_value = (R_max - R_at_max_size) / R_max if R_max != 0 else 0
                ssi_neurons.append(ssi_value)

                # SSI for all contrasts
                for c_idx in range(n_contrasts):
                    R_max_c = mags[c_idx].max()
                    R_at_max_size_c = mags[c_idx, -2:].mean()
                    ssi_all_neurons[neuron, c_idx] = (R_max_c - R_at_max_size_c) / R_max_c if R_max_c != 0 else 0

            # Append per-session arrays to group lists
            pref_c_list.append(np.array(pref_c_neurons))
            pref_s_list.append(np.array(pref_s_neurons))
            ssi_list.append(np.array(ssi_neurons))
            ssi_all_c_list.append(ssi_all_neurons)

            # Percentages per contrast
            for c in contrasts:
                pct = 100 * contrast_counts[c] / n_neurons if n_neurons > 0 else 0
                preferred_contrast_pct[group][c].append(pct)

            # Percentages per size
            for s in sizes:
                pct = 100 * size_counts[s] / n_neurons if n_neurons > 0 else 0
                preferred_size_pct[group][s].append(pct)

        # Concatenate all sessions for this group
        preferred_contrast[group] = np.concatenate(pref_c_list)
        preferred_size[group] = np.concatenate(pref_s_list)
        ssi_pref[group] = np.concatenate(ssi_list)
        ssi_all_contrasts[group] = np.vstack(ssi_all_c_list)  # n_total_neurons x n_contrasts

    return preferred_contrast, preferred_size, preferred_contrast_pct, preferred_size_pct, ssi_pref, ssi_all_contrasts


def adaptation_index(sub_protocols, groups_id, mag_trial_indiv, first=3, last=3):
    groups = list(groups_id.keys())
    AI = {group: {} for group in list(groups_id.keys())}
    for group in groups:
        for protocol in sub_protocols:
            magnitudes = mag_trial_indiv[group][protocol]
            if magnitudes.shape[1] < first + last:
                raise ValueError(f"Number of trials in early and late exceeds the total number of trials. n_trials: {magnitudes.shape[1]}")
            early = magnitudes[:, :first]
            early = np.mean(early, axis=1)
            late = magnitudes[:, -last:]
            late = np.mean(late, axis=1)
            index = np.divide(early - late, early + late, out=np.zeros_like(early), where=(early + late)!=0)
            AI[group][protocol]=index # adaptation index values range from -1 to 1
    
    return AI


def process_group(df, groups_id, attr, valid_sub_protocols, sub_protocols, protocol_name, selection_method, group_name, frame_rate, magnitude_method, get_centered, plot, red_ch = 'green', direction = 'max'):
    #Define trial period names based on attribute
    period_names, trial_periods = get_period_names(attr)
    # Initialize group-level containers
    suppression_groups, magnitude_groups, stim_groups, nb_neurons, avg_groups, sem_groups, cmi_groups, ITI_groups, proportions_groups, individual_groups, mag_per_session = [], [], [], [], [], [], [], [], [], [], []
    perTrials_groups = {group: {} for group in list(groups_id.keys())} #Will contain the average response per trial for each protocol, per group
    mag_trials = {group: {} for group in list(groups_id.keys())} #Will contain the magnitude of the response to each protocol for each trial of each protocol, per group
    sem_trials = {group: {} for group in list(groups_id.keys())} #Will contain the SEM of the response to each protocol for each trial of each protocol, per group
    mag_trial_indiv = {group: {} for group in list(groups_id.keys())} # individual magnitudes per trials per neuron for all protocols

    # Temporary containers to accumulate per-session trial-vectors
    mag_trials_sessions = {group: {protocol: [] for protocol in sub_protocols} for group in list(groups_id.keys())}

    #loop over groups (e.g. WT and KO)
    for key in groups_id.keys():
        df_filtered = df[df["Genotype"] == key] 

        print(f"\n-------------------------- Processing {key} group --------------------------")

        all_neurons = 0
        #Initialize protocol-level containers
        magnitude = {protocol: [] for protocol in sub_protocols} #magnitude of the response to each protocol for each neuron
        avg_data = {protocol: [] for protocol in sub_protocols} #trial-averaged traces per protocol, per session
        stim_mean = {protocol: [] for protocol in sub_protocols} #mean magnitude of response to for each protocol, per session
        single_neurons_group = {protocol: [] for protocol in sub_protocols} #individual traces of each neuron for each protocol
        single_neurons_session = {protocol: [] for protocol in sub_protocols}  #individual traces of each neuron for each protocol, per session
        proportion_list = [] #proportion of responsive neurons per session
        perTrials = {protocol: {} for protocol in sub_protocols} #Will contain the average response per trial for each protocol, for one group

        
        for k in range(len(df_filtered)):
            #get the session path
            mouse_id = df_filtered["Mouse_id"].iloc[k]
            session_id = df_filtered["Session_id"].iloc[k]
            output_id = int(df_filtered["Output_id"].iloc[k])
            session_path = os.path.join(df_filtered["Session_path"].iloc[k], f"{session_id}_output_{output_id}")

            print(f"\nSession id: {session_id}\n  Mouse id : {mouse_id}\n     Session path: {session_path}")

            validity, trials, stimuli_df = load_session_data(session_path)
            if red_ch == 'red-green':
                red_path = os.path.join(session_path, 'red_channel/red_green_cells.npy')
                if not os.path.exists(red_path):
                    print('No red-green file found, skipping this session')
                    continue
            elif red_ch == 'green-only':
                red_path = os.path.join(session_path, 'red_channel/only_green.npy')
                if not os.path.exists(red_path):
                    print('No green only file found, skipping this session')
                    continue
            else:
                red_path = None
            valid_neurons, proportion = select_neurons(red_path, validity, valid_sub_protocols, selection_method, group_name,
                   get_centered, stimuli_df, trials, period_names, attr, plot, direction = 'max') #extract responsive neurons (and centered if get_centered = True)
            #Uncomment if you want to select inverse-tuned neurons
            """valid_neurons = np.array(valid_neurons)
            ff_id = stimuli_df[stimuli_df.name == 'center-surround_high_contrast-iso-1.0'].index[0]
            inverse10_id = stimuli_df[stimuli_df.name == 'surround-iso_ctrl-10-1.0'].index[0]
            inverse20_id = stimuli_df[stimuli_df.name == 'surround-iso_ctrl-20-1.0'].index[0]
            ff_response = trials[period_names[1]][ff_id][valid_neurons,int(0.5*frame_rate):].mean(axis=1)
            inverse10_response = trials[period_names[1]][inverse10_id][valid_neurons,int(0.5*frame_rate):].mean(axis=1)
            inverse20_response = trials[period_names[1]][inverse20_id][valid_neurons,int(0.5*frame_rate):].mean(axis=1)
            mask = (inverse10_response > ff_response) | (inverse20_response > ff_response)
            valid_neurons = valid_neurons[mask]"""
            all_neurons+=len(valid_neurons)
            proportion_list.append(proportion)
            print(f"Proportion of centered responsive neurons: {proportion}, Number of centered responsive neurons: {len(valid_neurons)}"
                    if get_centered else
                    f"Proportion of responsive neurons: {proportion}, Number of responsive neurons: {len(valid_neurons)}")

            for protocol in sub_protocols:
                
                stim_id = stimuli_df[stimuli_df.name == protocol].index[0]
                n_trials = trials[trial_periods[1]][stim_id].shape[1]
                all_magnitudes = np.zeros((len(valid_neurons), n_trials))  # each row = a neuron, each column = trial

                # Get traces from responsive-neurons for that protocol from pre, stim and post periods and concatenate along time
                traces_sep = [trials[period][stim_id][valid_neurons, :] for period in period_names]
                traces_concat = np.concatenate(traces_sep, axis=1)
                magnitude_per_neuron = compute_magnitude(frame_rate, traces_concat, magnitude_method)
                single_neurons_session[protocol].append(magnitude_per_neuron)  
                # Merge individual traces into group-level container
                if len(single_neurons_group[protocol]) == 0:
                    single_neurons_group[protocol] = traces_concat
                else:
                    min_len = min(single_neurons_group[protocol].shape[1], traces_concat.shape[1])
                    single_neurons_group[protocol] = np.vstack([
                        single_neurons_group[protocol][:, :min_len],
                        traces_concat[:, :min_len]])

                avg_session_trace = np.nanmean(traces_concat, axis=0) # average trace of all neurons in that session and for that protocol
                avg_data[protocol].append(avg_session_trace)

                stim_traces = trials[period_names[1]][stim_id][valid_neurons, :] #extract traces in the stim period for all neurons in that session
                mag_per_neuron = compute_magnitude(frame_rate, stim_traces, magnitude_method)
                # Calculate the average response magnitude across all neurons in that session (method determined by magnitude_method)
                mean_magnitude_session = np.mean(mag_per_neuron)  # average over neurons in that session
                stim_mean[protocol].append(mean_magnitude_session)
                #Store the average response of each neuron to that protocol
                magnitude[protocol].append(mag_per_neuron) #magnitude values for this protocol per neuron

                # Now compute the average response per trial for each neuron, subtracting the baseline of that trial
                session_mag_list = []
                
                for trial in range(0,n_trials):
                    avg_trial = []
                    # Only compute baseline if attr == 'dFoF0-baseline'
                    if attr == 'dFoF0-baseline':
                        baseline = np.mean(trials['pre_trial_fluorescence'][stim_id][valid_neurons, trial, :], axis=1)
                    
                    for trial_period in trial_periods:
                        trial_trace = trials[trial_period][stim_id][valid_neurons, trial, :]
                        if attr == 'dFoF0-baseline':
                            trial_trace_baselined = trial_trace - baseline[:, np.newaxis]
                        elif attr == 'z_scores':
                            trial_trace_baselined = trial_trace  # already normalized
                        if trial_period == trial_periods[1]:  # only compute magnitude during stimulus period
                            response_magnitudes = compute_magnitude(frame_rate, trial_trace_baselined, magnitude_method)
                            all_magnitudes[:, trial] = response_magnitudes
                            mag_trial = np.mean(response_magnitudes)
                            session_mag_list.append(mag_trial)
                        avg_period = np.mean(trial_trace_baselined, axis=0) # average over neurons of the trial period (pre, stim or post)
                        avg_trial.append(avg_period)
                    avg_trial = np.concatenate(avg_trial, axis=0) #concatenate all periods of that trial
                    perTrials[protocol].setdefault(trial, []).append(avg_trial) # collect this session's average trace for that trial (one entry per session)
                mag_trials_sessions[key][protocol].append(session_mag_list)
                if protocol not in mag_trial_indiv[key]:
                    mag_trial_indiv[key][protocol] = [all_magnitudes]
                else:
                    mag_trial_indiv[key][protocol].append(all_magnitudes)
        # Average each trial's trace across sessions (mean of session averages, like mag_trials).
        # Traces are truncated to the shortest session; a trial number only present in some
        # sessions is averaged over those sessions.
        for protocol in perTrials:
            for trial, session_traces in perTrials[protocol].items():
                min_len = min(len(tr) for tr in session_traces)
                perTrials[protocol][trial] = np.nanmean(
                    np.stack([tr[:min_len] for tr in session_traces], axis=0), axis=0)
        perTrials_groups[key] = perTrials # store the average response per trial for each protocol, for that group
        
        for protocol in magnitude.keys():
            magnitude[protocol] = np.concatenate(magnitude[protocol])

        if ("surround-mod" in protocol_name or "size-tuning" in protocol_name) and len(sub_protocols) == 2:
            cmi = compute_cmi(magnitude, sub_protocols[1], sub_protocols[0])
            suppression = compute_suppression(magnitude, sub_protocols[0], sub_protocols[1])
            ITI = []
        elif ("surround-mod" in protocol_name or "size-tuning" in protocol_name) and len(sub_protocols) == 3:
            ITI = compute_ITI(magnitude, sub_protocols[0], sub_protocols[1], sub_protocols[2])
            cmi, suppression = [], []
        else :
            cmi, suppression, ITI = [], [], []

        print(f"\nNumber of {key} neurons: {all_neurons}")

        # Concatenate all neuron arrays into one array per protocol
        for protocol in sub_protocols:
            #avg_data[protocol] = np.stack(avg_data[protocol], axis=0)
            min_len = min(arr.shape[-1] for arr in avg_data[protocol])

            # Truncate all arrays to that length
            trimmed_arrays = [arr[..., :min_len] for arr in avg_data[protocol]]

            # Now stack safely
            avg_data[protocol] = np.stack(trimmed_arrays, axis=0)
            sessions_mag = mag_trials_sessions[key][protocol]  # list of lists: n_sessions x n_trials

            # Convert to array (n_sessions, n_trials)
            mag_arr = np.array(sessions_mag)  # shape (n_sessions, n_trials)
            # Compute mean across sessions for each trial
            mag_mean_per_trial = np.mean(mag_arr, axis=0)
            # Compute SEM across sessions for each trial (use ddof=0; stats.sem does nansafe handling)
            mag_sem_per_trial = stats.sem(mag_arr, axis=0)

            mag_trials[key][protocol] = mag_mean_per_trial.tolist()
            sem_trials[key][protocol] = mag_sem_per_trial.tolist()

            mag_trial_indiv[key][protocol] = np.concatenate(mag_trial_indiv[key][protocol], axis=0) #concatenate individual neuron values from different sessions


        # Compute average and SEM across neurons
        avg = {protocol: np.nanmean(avg_data[protocol], axis=0) for protocol in sub_protocols} 
        sem = {protocol: stats.sem(avg_data[protocol], axis=0, nan_policy='omit') for protocol in sub_protocols}
        print(f"List of % of responsive neurons per session for {key}: {proportion_list}")

        suppression_groups.append(suppression)
        magnitude_groups.append(magnitude)
        stim_groups.append(stim_mean)
        nb_neurons.append(all_neurons)
        avg_groups.append(avg)
        sem_groups.append(sem)
        cmi_groups.append(cmi)
        ITI_groups.append(ITI)
        proportions_groups.append(proportion_list)
        individual_groups.append(single_neurons_group)
        mag_per_session.append(single_neurons_session)
        

    return suppression_groups, magnitude_groups, stim_groups, nb_neurons, avg_groups, sem_groups, cmi_groups, ITI_groups, proportions_groups, individual_groups, perTrials_groups, mag_trials, sem_trials, mag_per_session, mag_trial_indiv



# ------------------- Data plotting --------------------------- #


def plot_protocol_overlap(groups_id, df, protocol_groups, save_path, fig_name):
    overlaps = {}

    # === Compute overlaps per session ===
    for group in groups_id.keys():
        overlaps[group] = {}
        df_filtered = df[df["Genotype"] == group]

        for k in range(len(df_filtered)):
            mouse_id = df_filtered["Mouse_id"].iloc[k]
            session_id = df_filtered["Session_id"].iloc[k]
            output_id = df_filtered["Output_id"].iloc[k]
            session_path = os.path.join(df_filtered["Session_path"].iloc[k],
                                        f"{session_id}_output_{output_id}")

            validity, _, _ = utils.load_data_session(session_path)
            exclusives, intersections, total_union = populations_overlap(validity, protocol_groups)

            # Exclusives
            for protocol in exclusives.keys():
                percent = 100 * len(exclusives[protocol]) / len(total_union)
                overlaps[group].setdefault(protocol, []).append(percent)

            # Intersections
            for intersect in intersections.keys():
                percent = 100 * len(intersections[intersect]) / len(total_union)
                overlaps[group].setdefault(intersect, []).append(percent)

    # === Prepare plot ===
    all_keys = sorted(
        set([key for group in overlaps.values() for key in group.keys()])
    )

    x = np.arange(len(all_keys))  # positions for each condition
    width = 0.2                    # horizontal offset for each group
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = {0: 'skyblue', 1: 'orange', 2: 'salmon', 3: 'grey'}
    n_groups = len(groups_id)
    offsets = np.linspace(-width*(n_groups-1)/2, width*(n_groups-1)/2, n_groups)

    # === Plot individual points ===
    for g_idx, group in enumerate(groups_id.keys()):
        color = colors[g_idx]
        for k, key in enumerate(all_keys):
            points = overlaps[group].get(key, [])
            ax.scatter(np.full(len(points), x[k] + offsets[g_idx]),
                       points,
                       color=color, label=group if k == 0 else "", alpha=0.8, s=60)

    # === Styling ===
    ax.set_xticks(x)
    ax.set_xticklabels(all_keys, rotation=45, ha='right')
    ax.set_ylabel('% of neurons')
    ax.set_title('Exclusive and overlapping responsive neuron populations (individual sessions)')
    ax.legend(title='Group', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    # === Save figure ===
    fig.savefig(os.path.join(save_path, f"{fig_name}_ProtocolOverlaps.png"), dpi=300)
    plt.show()

    # === Save Excel ===
    # Convert overlaps dict to DataFrame with keys as rows and groups as columns
    df_out = pd.DataFrame(index=all_keys, columns=groups_id.keys())
    for group in groups_id.keys():
        for key in all_keys:
            values = overlaps[group].get(key, [])
            df_out.loc[key, group] = ', '.join(f'{v:.2f}' for v in values)

    excel_path = os.path.join(save_path, f"{fig_name}_ProtocolOverlaps.xlsx")
    df_out.to_excel(excel_path)
    print(f"Excel file saved to: {excel_path}")

    return overlaps


def plot_MI_control(groups_id, magnitude_groups, sub_protocols, save_path, fig_name, attr, contrasts):
    pattern = r'[-]([\d.]+)$'
    
    # Extract contrast values and protocol types
    contrast_values = []
    protocol_type = []
    for protocol in sub_protocols:
        stim = protocol.split('-')[0:-1]
        stim = '-'.join(stim)
        match = re.search(pattern, protocol)
        if match:
            contrast = float(match.group(1))
            contrast_values.append(contrast)
        if stim not in protocol_type:
            protocol_type.append(stim)
    contrast_values = sorted(np.unique(contrast_values))
    
    # Create a single figure
    fig, ax = plt.subplots(1, len(contrasts), figsize=(6 * len(sub_protocols), 6), squeeze=False)
    with pd.ExcelWriter(os.path.join(save_path, f"{fig_name}_MItocontrol_{attr}.xlsx")) as writer:
        for i,contrast in enumerate(contrast_values):
            protocol1 = f'{protocol_type[0]}-{contrast}'
            protocol2 = f'{protocol_type[1]}-{contrast}'
            print(f"Computing MI at contrast {contrast} using protocols {protocol1} and {protocol2}")
            # Loop over groups and plot on the same axes
            MI_groups = {group: [] for group in groups_id.keys()}
            for group in groups_id.keys():
                magnitude = magnitude_groups[groups_id[group]]
                MI_list = []
                MI = (magnitude[protocol2] - magnitude[protocol1])/ (magnitude[protocol2] + magnitude[protocol1])
                MI_groups[group] = MI
            MI_WT = MI_groups[list(groups_id.keys())[0]]
            MI_KO = MI_groups[list(groups_id.keys())[1]]
            genotype = [list(groups_id.keys())[0]] * len(MI_WT) + [list(groups_id.keys())[1]] * len(MI_KO)
            labels = ['<-1.5', '-1.5 to -1.25', '-1.25 to -1', '-1 to -0.75', '-0.75 to -0.5', '-0.5 to -0.25', '-0.25 to 0', '0 to 0.25', '0.25 to 0.5', '0.5 to 0.75', '0.75 to 1', '1 to 1.25', '1.25 to 1.5', '>1.5']
            bins = [-float('inf'), -1.5, -1.25, -1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, float('inf')]
            labels_list = []
            for l in [MI_WT, MI_KO]:
                labeled = pd.cut(l, bins=bins, labels=labels)
                labels_list += labeled.astype(str).tolist()
            df = pd.DataFrame({"Genotype" : genotype, "MI" : pd.Categorical(labels_list, categories=labels, ordered=True)})
            ax[0, i].set_title(f'Contrast: {contrast}')
            sns.histplot(df, x="MI", hue="Genotype", common_norm = False, shrink=.8,
                stat="percent", element='step', ax=ax[0, i], alpha=0)
            ax[0, i].set_ylabel('Proportion of neurons (%)')
            ax[0, i].tick_params(rotation=45)
            stat_mwu, p_value_mwu = mannwhitneyu(np.array(MI_WT), np.array(MI_KO), alternative='two-sided')
            p_value_1 = wilcoxon(np.array(MI_WT), alternative='two-sided')[1]
            p_value_2 = wilcoxon(np.array(MI_KO), alternative='two-sided')[1]
            textstr = (
                f'{list(groups_id.keys())[0]} median = {np.median(MI_WT):.2f}, p (vs 0) = {p_value_1:.3g}\n'
                f'{list(groups_id.keys())[1]} median = {np.median(MI_KO):.2f}, p (vs 0) = {p_value_2:.3g}\n'
                f'{list(groups_id.keys())[0]} vs {list(groups_id.keys())[1]} (Mann–Whitney) p = {p_value_mwu:.3g}'
            )
            # Position textbox on plot
            ax[0, i].text(0.99, 0.97, textstr,
                        transform=ax[0, i].transAxes,
                        fontsize=9, verticalalignment='top', horizontalalignment='right',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85))
            
            #save in an excel sheet
            # Count neurons per bin per genotype
            bin_counts = df.groupby(["Genotype", "MI"], observed=False).size().reset_index(name="Count")

            # Pivot so that each column is a genotype
            pivot_df = bin_counts.pivot(index="MI", columns="Genotype", values="Count").fillna(0)

            # Optionally convert counts to percentages
            pivot_df_percent = pivot_df.div(pivot_df.sum(axis=0), axis=1) * 100
            # Save to Excel sheet for this contrast
            pivot_df_percent.to_excel(writer, sheet_name=f"contrast_{contrast}")
    fig.suptitle(f"MI for {protocol_type[1]} vs {protocol_type[0]} for {list(groups_id.keys())[0]} and {list(groups_id.keys())[1]} neurons",
             fontsize=14) 
    fig.tight_layout()
    
    
    fig.savefig(os.path.join(save_path, f"{fig_name}_MItoControl_{attr}.jpeg"), dpi=300)
    plt.show()


def XY_magnitudes(groups_id, magnitude_groups, sub_protocols, protocol_validity, save_path, attr):

    color = {'WT': '#BB81BE', 'KO': '#568B86'}

    if len(sub_protocols) == 2:
        protocol_x = sub_protocols[0]
        protocol_y = sub_protocols[1]

        # Prepare Excel workbook
        excel_path = os.path.join(save_path, f"{protocol_x}_vs_{protocol_y}.xlsx")
        wb = Workbook()
        wb.remove(wb.active)  # Remove default empty sheet

        plt.figure(figsize=(6, 6))

        for group in groups_id.keys():

            magnitude = magnitude_groups[groups_id[group]]
            x_values = magnitude[protocol_x]
            y_values = magnitude[protocol_y]

            # Clamp values
            x_values = np.clip(x_values, -5.0, 30)
            y_values = np.clip(y_values, -5.0, 30)

            # Add to Excel
            ws = wb.create_sheet(title=group)
            ws.append([f"Magnitude_{protocol_x}", f"Magnitude_{protocol_y}"])
            for x, y in zip(x_values, y_values):
                ws.append([float(x), float(y)])

            # Scatter plot
            plt.scatter(x_values, y_values, marker='o', c=color[group], alpha=0.5, label=f'{group} neurons')

        # Add dashed x=y line
        lims = [-5.0, 30]
        plt.plot(lims, lims, 'k--', alpha=0.7, label="x = y")

        # FIXED TICKS
        # Regular ticks from 0 to 30 with 0.5 spacing
        regular_ticks = np.arange(0, 30.01, 5)  # 0, 0.5, 1.0, 1.5, 2.0

        # Add the special edge ticks
        ticks = np.concatenate(([-5.0], regular_ticks))  # -5.0 and 30.0 are outside the normal range
        tick_labels = []
        for t in ticks:
            if t == -5.0:
                tick_labels.append("<-5.0")
            elif t == 30.0:
                tick_labels.append(">30.0")
            else:
                tick_labels.append(f"{t:.1f}")
        plt.xlabel(f"Magnitude of response to {protocol_x}")
        plt.ylabel(f"Magnitude of response to {protocol_y}")
        plt.xticks(ticks, tick_labels)
        plt.yticks(ticks, tick_labels)
        plt.title(f"Response magnitudes ({attr}) for "
                  f"{str(protocol_validity)+'-responsive' if not get_centered else 'centered'} neurons")
        plt.legend()
        plt.gca().set_aspect('equal', adjustable='box')

        # Save figure
        fig_name = f"{protocol_x}_vs_{protocol_y}"
        plt.savefig(os.path.join(save_path, f"{fig_name}_magnitude_response_{attr}.jpeg"), dpi=300)
        plt.savefig(os.path.join(save_path, f"{fig_name}_magnitude_response_{attr}.jpeg"), dpi=600)
        plt.show()

        # Save Excel file
        wb.save(excel_path)
        print(f"Excel file saved at: {excel_path}")

    else:
        print(f"XY plot is not available for {len(sub_protocols)} protocols. Please select 2 protocols to compare.")
        print(f"Current protocols: {sub_protocols}")
        return None


def mean_mag_per_protocol(groups_id, magnitude_groups, sub_protocols, save_path, fig_name, attr):
    """
    Plot the mean ± SEM of response magnitude to each protocol for both groups,
    and save individual neuron values in a separate Excel sheet.
    """
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import os

    palette = ['orange', 'skyblue', 'green', 'red']  # extend if needed
    group_keys = list(groups_id.keys())
    color = {k: palette[i % len(palette)] for i, k in enumerate(group_keys)}
    width = 0.5
    offset = (len(group_keys) + 1) * width  # spacing between protocols

    fig, ax = plt.subplots(figsize=(8, 6))

    x_ticks = []
    x_labels = []
    summary_data = []

    # Prepare dict for individual neuron values
    indiv_values = {}

    for protocol in sub_protocols:
        for key in group_keys:
            magnitudes = magnitude_groups[groups_id[key]][protocol]
            mean_magnitude = np.mean(magnitudes)
            sem_magnitude = np.std(magnitudes) / np.sqrt(len(magnitudes))
            n_neurons = len(magnitudes)

            # Store stats for summary
            summary_data.append({
                "Protocol": protocol,
                "Group": key,
                "Mean": mean_magnitude,
                "SEM": sem_magnitude,
                "N_neurons": n_neurons
            })

            # Store individual values for Excel
            col_name = f"{key}_{protocol}"
            indiv_values[col_name] = magnitudes

            # Plot
            i = sub_protocols.index(protocol)
            j = group_keys.index(key)
            x = offset * i + width * j
            x_ticks.append(x)
            x_labels.append(f'{protocol}\n{key}')
            ax.bar(x, mean_magnitude, width=width, color=color[key], edgecolor='black', label=key if i == 0 else "")
            ax.errorbar(x, mean_magnitude, yerr=sem_magnitude, fmt='none', ecolor='black', capsize=5, linewidth=1.2)

    # Labeling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.set_ylabel('Magnitude of response')
    ax.set_title(f'Mean ± SEM of response magnitude ({attr})')
    ax.legend()

    plt.tight_layout()

    # Save figure
    fig.savefig(os.path.join(save_path, f"{fig_name}_mean_magnitude_{attr}.jpeg"), dpi=300)
    plt.show()

    # Convert summary to DataFrame
    df_summary = pd.DataFrame(summary_data)

    # Convert individual values to DataFrame (align lengths)
    max_len = max(len(v) for v in indiv_values.values())
    for k in indiv_values:
        # Pad with NaN so all columns have the same length
        if len(indiv_values[k]) < max_len:
            indiv_values[k] = np.pad(indiv_values[k], (0, max_len - len(indiv_values[k])), constant_values=np.nan)
    df_indiv = pd.DataFrame(indiv_values)

    # Save to Excel with two sheets
    excel_path = os.path.join(save_path, f"{fig_name}_mean_magnitude_{attr}.xlsx")
    with pd.ExcelWriter(excel_path) as writer:
        df_summary.to_excel(writer, sheet_name='Summary', index=False)
        df_indiv.to_excel(writer, sheet_name='IndividualValues', index=False)


def plot_perc_responsive(groups_id, proportions_groups, save_path, fig_name):
    """
    Function to plot the % of responsive neurons per session for WT and KO groups,
    and save the values in an Excel file.
    """
    palette = ['orange', 'skyblue', 'green', 'red']  # add more colors if needed
    group_keys = list(groups_id.keys())
    color = {k: palette[i] for i, k in enumerate(group_keys)}
    x_ticks = []
    x_labels = []
    width = 0.5
    offset = 0.75  # spacing between WT and KO

    fig, ax = plt.subplots(figsize=(6, 6))
    results = []

    for i, key in enumerate(groups_id.keys()):
        x = offset * i
        x_ticks.append(x)
        x_labels.append(key)
        proportions = proportions_groups[groups_id[key]]
        mean_proportion = np.mean(proportions)  # Bar height: mean

        # Plot
        ax.bar(x, mean_proportion, width=width, color=color[key], edgecolor='black', label=key)
        ax.scatter([x] * len(proportions), proportions, color='black', zorder=10)

        # Store values
        for p in proportions:
            results.append({
                "Group": key,
                "Proportion": p
            })
        results.append({
            "Group": key,
            "Proportion": "Mean",
            "Value": mean_proportion
        })

    # Statistics
    stats_result = {}
    if len(proportions_groups) == 2:
        stat, p = mannwhitneyu(proportions_groups[0], proportions_groups[1], alternative='two-sided')
        stats_result = {"Test": "Mann-Whitney U", "U-statistic": stat, "p-value": p}

        # Annotate p-value
        y_max = max(np.max(proportions_groups[0]), np.max(proportions_groups[1])) + 1
        ax.plot(x_ticks, [y_max, y_max], color='black', linewidth=1.5)
        ax.text(offset/2, y_max + 0.05, f"M-W p = {p:.3g}", ha='center', va='bottom', fontsize=11)

    # Labeling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, ha='right')
    ax.set_ylabel('Proportion of neurons')
    ax.set_title(f'% of {str(valid_sub_protocols)+"-responsive" if not get_centered else "centered"} neurons')
    plt.tight_layout()

    # Save figure
    fig.savefig(os.path.join(save_path, f"{fig_name}_barplot_%responsive.jpeg"), dpi=300)
    plt.show()

    # Save Excel
    df = pd.DataFrame(results)
    excel_path = os.path.join(save_path, f"{fig_name}_%responsive.xlsx")
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Values", index=False)
        if stats_result:
            pd.DataFrame([stats_result]).to_excel(writer, sheet_name="Statistics", index=False)

def plot_avg_session(groups_id, stim_groups, attr, save_path, fig_name, protocols):
    
    colors = {0: 'orange', 1: 'skyblue', 2: 'salmon', 3: 'grey'}

    fig, ax = plt.subplots(figsize=(8, 7))

    x_ticks = []
    x_labels = []
    width = 0.5
    offset = (len(groups_id.keys()) + 1) * width # spacing between groups
    excel_data = {}
    for i, protocol in enumerate(protocols):

        for k, group in enumerate(groups_id.keys()):
            x = offset * i + width * k
            x_ticks.append(x)
            x_labels.append(f'{protocol}\n{group}')

            stim_mean = stim_groups[groups_id[group]][protocol]
            stim_global_mean = np.mean(stim_mean)
            col_name = f"{group}_{protocol}_session_avg"
            excel_data[col_name] = stim_mean

            ax.bar(x, stim_global_mean, color=colors[k], width=width, edgecolor='black', label=group if i == 0 else "")
            ax.scatter([x] * len(stim_mean), stim_mean, color='black', zorder=10)

        if len(groups_id) == 2 :
            # Mann–Whitney U test
            stat, p = mannwhitneyu(stim_groups[0][protocol], stim_groups[1][protocol], alternative='two-sided')

            # Annotate p-value
            y_max = max(np.max(stim_groups[0][protocol]), np.max(stim_groups[1][protocol])) + 0.2
            ax.plot([x_ticks[2*i], x_ticks[2*i+1]], [y_max, y_max], color='black', linewidth=1.5)
            ax.text(np.mean([x_ticks[2*i], x_ticks[2*i+1]]), y_max + 0.005, f"M-W p = {p:.3g}", ha='center', va='bottom', fontsize=11)

    # Labeling
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45, ha='right')
    ax.set_ylabel(f'Mean stimulus response ({attr})')
    ax.set_title('Session-averaged responses during stimulus')
    ax.legend()
    plt.tight_layout()

    fig.savefig(os.path.join(save_path, f"{fig_name}_barplot_stim_response_{attr}.jpeg"), dpi=300)
    plt.show()

    #Save values in Excel
    # Find the longest list length
    max_len = max(len(v) for v in excel_data.values())

    # Pad shorter lists with None
    padded = {k: v + [None]*(max_len - len(v)) for k, v in excel_data.items()}
    excel_path = os.path.join(save_path, f"{fig_name}_avgs_PerSession_{attr}.xlsx")
    pd.DataFrame(padded).to_excel(excel_path, index=False)

def graph_averages(frame_rate, groups_id, fig_name, attr, save_path, protocols, protocol_validity, avg_groups, sem_groups, nb_neurons):
    """
    Function to plot the average z-scores or dFoF0 for responsive neurons.
    """
    groups = list(groups_id.keys())
    # Select colors for each group and protocol
    group_palette = ['skyblue', 'orange', 'green', 'red', 'purple']  
    protocol_palette = ['steelblue', 'peru', 'yellow', 'pink']
    #create a figure with subplots 
    n_groups = len(groups)
    n_subplots = n_groups + 1  if n_groups >= 2 else n_groups
    fig, axs = plt.subplots(1, n_subplots, figsize=(n_subplots*8.5, 7))
    # Ensure axs is always a 1D array, even if n_subplots == 1
    if n_subplots == 1:
        axs = np.array([axs])

    # Build a dict for DataFrame export
    excel_dict = {}
    colors = {}
    min_groups = None
    for i, group in enumerate(groups):
        colors[group] = {}
        avg = avg_groups[groups_id[group]]
        sem = sem_groups[groups_id[group]]
        neurons = nb_neurons[groups_id[group]]
        
        # Get minimum length among all protocols
        min_len = min(len(avg[protocol]) for protocol in protocols)
        if min_groups is None:
            min_groups = min_len
        elif min_len < min_groups:
            min_groups = min_len

        # Generate time vector accordingly
        time = np.linspace(0, min_len, min_len) / frame_rate - 1  # time in seconds
        # Save time only once
        if "Time (s)" not in excel_dict:
            excel_dict["Time (s)"] = time
        if n_groups>=2:
            for protocol in protocols:
                group_color = group_palette[i % len(group_palette)]
                # Store data for Excel
                # Add avg & sem columns to dict
                avg_col_name = f"{group}_{protocol}_avg"
                sem_col_name = f"{group}_{protocol}_sem"
                excel_dict[avg_col_name] = avg[protocol][:min_len].tolist()
                excel_dict[sem_col_name] = sem[protocol][:min_len].tolist()

                axs[-1].plot(time, avg[protocol][:min_len], color=group_color, label=f"{group}, {protocol}, {neurons} neurons")
                axs[-1].fill_between(time,
                                avg[protocol][:min_len] - sem[protocol][:min_len],
                                avg[protocol][:min_len] + sem[protocol][:min_len],
                                color=group_color, alpha=0.3)
            
        # plot each group separately
        for j,protocol in enumerate(protocols):
            if n_groups ==1:
                avg_col_name = f"{group}_{protocol}_avg"
                sem_col_name = f"{group}_{protocol}_sem"
                excel_dict[avg_col_name] = avg[protocol][:min_len].tolist()
                excel_dict[sem_col_name] = sem[protocol][:min_len].tolist()
            protocol_color = protocol_palette[j % len(protocol_palette)]
            axs[i].plot(time, avg[protocol][:min_len], color=protocol_color, label=f"{group} {protocol}, {neurons} neurons")
            axs[i].fill_between(time,
                            avg[protocol][:min_len] - sem[protocol][:min_len],
                            avg[protocol][:min_len] + sem[protocol][:min_len], color=protocol_color,
                            alpha=0.3)
        axs[i].set_xticks(np.arange(-1, time[-1] + 1, 1))
        axs[i].set_xlabel("Time (s)")
        axs[i].set_ylabel('Average dF/F0 - baseline' if attr == 'dFoF0-baseline' else 'Average z-scored dF/F0')
        axs[i].set_title(f"Average {attr} for {str(protocol_validity)+'-responsive neurons' if not get_centered else 'centered neurons'} for {group}s")
        axs[i].legend(loc='upper left', bbox_to_anchor=(1.05, 1))
    if n_groups>=2:
        axs[-1].set_xticks(np.arange(-1, time[-1] + 1, 1))
        axs[-1].set_xlabel("Time (s)")
        axs[-1].set_ylabel('Average dF/F0 - baseline' if attr == 'dFoF0-baseline' else 'Average z-scored dF/F0')
        axs[-1].set_title(f"Average {attr} for {str(protocol_validity)+'-responsive neurons' if not get_centered else 'centered neurons'} comparing groups")
        axs[-1].legend(loc='upper left', bbox_to_anchor=(1.05, 1))

    # Hide the unused subplot (bottom-right)
    fig.tight_layout()
    fig.subplots_adjust(hspace=0.2)
    fig.savefig(os.path.join(save_path, f"{fig_name}_averages_{attr}.jpeg"), dpi=300, bbox_inches='tight')
    plt.show()

    for col in excel_dict.keys():
        excel_dict[col] = excel_dict[col][:min_groups]
    # Create DataFrame and save to Excel
    df = pd.DataFrame(excel_dict)
    excel_path = os.path.join(save_path, f"{fig_name}_averages_{attr}.xlsx")
    df.to_excel(excel_path, index=False)


def plot_per_trial(groups_id, nb_neurons, perTrials_groups, sub_protocols, frame_rate, dt_prestim, fig_name, attr, save_path):
    """
    Function to plot the average z-scores or dF/F0 - baseline per trial for all neurons if get_valid is False or only responsive neurons if get_valid is True.
    """
    excel_dict = {}
    for group in groups_id.keys():
        # One subplot per protocol
        fig, ax = plt.subplots(1, len(sub_protocols), figsize=(6 * len(sub_protocols), 6), squeeze=False)
        ax = ax[0]
        file1 = f"{group}_perTrial_{fig_name}_{attr}_responsive.jpeg"
        neurons = nb_neurons[groups_id[group]]

        for i, protocol in enumerate(sub_protocols):
            # Get trial traces
            trials = list(perTrials_groups[group][protocol].values())

            # Find minimal trial length
            min_len = min(len(tr) for tr in trials)
            # Truncate all to same length
            trials = [tr[:min_len] for tr in trials]

            # Build time vector
            time = np.linspace(0, min_len, min_len) / frame_rate - dt_prestim

            # Save to excel_dict (note: same length for all)
            excel_dict['Time (s)'] = time
            excel_dict[f'nb_neurons_{protocol}'] = [neurons] + [''] * (len(time) - 1)

            n_trials = len(trials)
            print(f"{group} - {protocol}: {n_trials} trials (length={min_len})")

            for trial_idx, trial_trace in enumerate(trials):
                excel_dict[f'{group}_{protocol}_trial{trial_idx + 1}'] = trial_trace
                ax[i].plot(time, trial_trace, label=f'Trial {trial_idx + 1}')

            ax[i].set_title(f'{protocol}')
            ax[i].axvline(0, color='k', linestyle='--', linewidth=1)
            ax[i].set_xlabel("Time (s)")
            ax[i].set_ylabel(f"Average {attr}")
            ax[i].legend()
            ax[i].set_xticks(np.arange(-1, round(time[-1]) + 1, 1))

        plt.suptitle(f"Mean {attr} ({neurons} responsive neurons) per trial for {group}s")
        plt.tight_layout()
        plt.savefig(os.path.join(save_path, file1), dpi=300)
        plt.show()

        # ✅ Ensure consistent column lengths
        min_len_all = min(len(v) for v in excel_dict.values())
        excel_dict = {k: v[:min_len_all] for k, v in excel_dict.items()}

        # Create DataFrame and save to Excel
        pd.DataFrame(excel_dict).to_excel(
            os.path.join(save_path, file1.replace('.jpeg', '.xlsx')),
            index=False
        )

def magnitude_per_trial(fig_name, save_path, nb_neurons, mag_trials, sem_trials, sub_protocols, groups_id):
    """
    Plot the average response magnitude (mean z-score or dF/F0 during stimulus)
    for each trial, one subplot per protocol.
    Each group is plotted side-by-side for comparison.
    Also saves ONE Excel file with one sheet per protocol.

    Parameters
    ----------
    fig_name : str
        Identifier for the saved files.
    save_path : str
        Folder where plots and Excel files are saved.
    nb_neurons : list
        List containing the number of neurons per group.
    mag_trials : dict
        mag_trials[group][protocol] = list of mean magnitudes per trial.
    sem_trials : dict
        sem_trials[group][protocol] = list of SEMs per trial.
    sub_protocols : list
        List of protocol names.
    groups_id : dict
        Dictionary of groups, e.g., {'WT': 0, 'KO': 1}.
    get_valid : bool
        Whether only valid (responsive) neurons were used.
    """

    fig, ax = plt.subplots(1, len(sub_protocols), figsize=(6 * len(sub_protocols), 6), squeeze=False)
    ax = ax[0]

    file_base = f"perTrial_magnitude_{fig_name}"
    excel_path = os.path.join(save_path, f"{file_base}.xlsx")

    # Colors and bar settings
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    bar_width = 0.35

    # Dictionary to hold DataFrames per protocol for Excel export
    excel_dfs = {}

    # Loop over protocols

    for i, protocol in enumerate(sub_protocols):
        trial_numbers = None
        excel_rows = []  # Each row = one group (e.g., WT, KO)
        columns = []

        for g_idx, group in enumerate(groups_id.keys()):
            magnitude = mag_trials[group][protocol]
            sem = sem_trials[group][protocol]
            neuron_count = nb_neurons[g_idx]
            n_trials = len(magnitude)
            trial_numbers = np.arange(1, n_trials + 1)

            # Plot bars side by side
            ax[i].bar(
                trial_numbers + g_idx * bar_width,
                magnitude,
                yerr=sem,
                capsize=4,
                width=bar_width,
                alpha=0.7,
                label=group,
                color=colors[g_idx % len(colors)]
            )

            # Build one Excel row (mean, sem pairs + neuron count)
            group_row = []
            for t in range(n_trials):
                group_row += [magnitude[t], sem[t]]
                # Build column names only once (first group)
                if g_idx == 0:
                    columns += [f"mean_trial{t+1}", f"sem_trial{t+1}"]

            group_row.append(neuron_count)
            excel_rows.append(group_row)

        # Add neuron count column name
        columns.append("nb_neurons")


        excel_dfs[protocol] = pd.DataFrame(excel_rows, index=list(groups_id.keys()), columns=columns)

        # Format axes
        ax[i].set_title(protocol)
        ax[i].set_xlabel("Trial")
        ax[i].set_ylabel("Mean Response Magnitude")
        ax[i].set_xticks(trial_numbers + bar_width / 2)
        ax[i].set_xticklabels(trial_numbers)
        ax[i].grid(alpha=0.3)
        ax[i].legend(title="Group")

    # --- Save figure ---
    plt.suptitle(f"Response Magnitude per Trial")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"{file_base}.jpeg"), dpi=300)
    plt.show()

    # --- Save one Excel file with multiple sheets ---
    with pd.ExcelWriter(excel_path) as writer:
        for protocol, df in excel_dfs.items():
            df.to_excel(writer, sheet_name=protocol, index_label='Group')

    print(f"✅ Plots and Excel file saved:\n{excel_path}")



def histplot(list1, list2=None, groups=None, save_path=None, fig_name=None, attr=None, variable="CMI"):
    """
    Function to plot a histogram for one or two groups.
    variable: 'CMI', 'suppression_index', 'AI' or 'ITI'
    """

    edgecolor = 'black'
    labels_list = []
    lists = [list1] if list2 is None else [list1, list2]


    if variable == "CMI":
        bins = [-float('inf'), -1.5, -1.25, -1, -0.75, -0.5, -0.25, 0,
                0.25, 0.5, 0.75, 1, 1.25, 1.5, float('inf')]
        labels = ['<-1.5', '-1.5 to -1.25', '-1.25 to -1', '-1 to -0.75',
                  '-0.75 to -0.5', '-0.5 to -0.25', '-0.25 to 0',
                  '0 to 0.25', '0.25 to 0.5', '0.5 to 0.75',
                  '0.75 to 1', '1 to 1.25', '1.25 to 1.5', '>1.5']

    elif variable == "suppression_index":
        bins = [-float('inf'), -2, -1.75, -1.5, -1.25, -1, -0.75,
                -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25, 1.5,
                1.75, 2, float('inf')]
        labels = ['<-2', '-2 to -1.75', '-1.75 to -1.5',
                  '-1.5 to -1.25', '-1.25 to -1', '-1 to -0.75',
                  '-0.75 to -0.5', '-0.5 to -0.25', '-0.25 to 0',
                  '0 to 0.25', '0.25 to 0.5', '0.5 to 0.75',
                  '0.75 to 1', '1 to 1.25', '1.25 to 1.5',
                  '1.5 to 1.75', '1.75 to 2', '>2']

    elif variable == 'AI':
        bins = np.linspace(-1, 1, 17)
        labels = [f"{round(bins[i],2)} to {round(bins[i+1],2)}"
                  for i in range(len(bins)-1)]

    elif variable == 'ITI':
        bins = np.linspace(0, 1, 11)
        labels = ['0 to 0.1', '0.1 to 0.2', '0.2 to 0.3',
                  '0.3 to 0.4', '0.4 to 0.5', '0.5 to 0.6',
                  '0.6 to 0.7', '0.7 to 0.8', '0.8 to 0.9',
                  '0.9 to 1']

    else:
        raise ValueError("Variable must be 'CMI', 'suppression_index', 'AI' or 'ITI'")

    # Categorize values
    for l in lists:
        labeled = pd.cut(l, bins=bins, labels=labels,
                         include_lowest=True)
        labels_list += labeled.astype(str).tolist()

    # Statistical tests only when comparing two groups
    if list2 is not None:
        stat_mwu, p_value_mwu = mannwhitneyu(
            np.array(list1), np.array(list2), alternative='two-sided'
        )

        if variable == 'ITI':
            p_value_1 = wilcoxon(np.array(list1) - 0.5, alternative='two-sided')[1]
            p_value_2 = wilcoxon(np.array(list2) - 0.5, alternative='two-sided')[1]
        else:
            p_value_1 = wilcoxon(np.array(list1), alternative='two-sided')[1]
            p_value_2 = wilcoxon(np.array(list2), alternative='two-sided')[1]

    # Build dataframe
    genotype = []
    for group, values in zip(groups, lists):
        genotype += [group] * len(values)

    df = pd.DataFrame({
        "Genotype": genotype,
        variable: pd.Categorical(labels_list, categories=labels, ordered=True)
    })

    # Plot
    fig, ax = plt.subplots(figsize=(8, 7))

    sns.histplot(
        df, x=variable, hue="Genotype",
        common_norm=False, shrink=.8, stat="percent",
        element='step', ax=ax, alpha=0
    )

    ax.set_ylabel('% of neurons')
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45)

    if list2 is None:
        ax.set_title(f"{variable} for {groups[0]}")
        textstr = f"{groups[0]} median = {np.median(list1):.2f}"
    else:
        ax.set_title(f"{variable} for {groups[0]} vs {groups[1]}")
        textstr = (
            f"{groups[0]} median = {np.median(list1):.2f}, "
            f"p {'(vs 0)' if variable != 'ITI' else '(vs 0.5)'} = {p_value_1:.3g}\n"
            f"{groups[1]} median = {np.median(list2):.2f}, "
            f"p {'(vs 0)' if variable != 'ITI' else '(vs 0.5)'} = {p_value_2:.3g}\n"
            f"{groups[0]} vs {groups[1]} (Mann–Whitney) p = {p_value_mwu:.3g}"
        )

    ax.text(
        0.99, 0.97, textstr,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment='top',
        horizontalalignment='right',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85)
    )

    plt.tight_layout()

    fig.savefig(
        os.path.join(save_path, f"histplot_{fig_name}_{variable}_{attr}.jpeg"),
        dpi=300
    )
    plt.show()

    # Count neurons per bin per genotype
    bin_counts = df.groupby(["Genotype", variable], observed=False).size().reset_index(name="Count")

    pivot_df = bin_counts.pivot(
        index=variable, columns="Genotype", values="Count"
    ).fillna(0)

    # Convert counts to percentages
    pivot_df_percent = pivot_df.div(pivot_df.sum(axis=0), axis=1) * 100

    # Raw data
    raw_df = pd.DataFrame({
        f"{group}_{variable}": pd.Series(values)
        for group, values in zip(groups, lists)
    })

    with pd.ExcelWriter(
        os.path.join(save_path, f"{fig_name}_{variable}_{attr}.xlsx")
    ) as writer:

        pivot_df_percent.to_excel(writer, sheet_name="Percentages")
        raw_df.to_excel(writer, sheet_name="Raw_data", index=False)



def representative_traces(frame_rate, suppression_groups, cmi_groups, magnitude_groups, groups_id,
                          individual_groups, sub_protocols, attr, save_path, fig_name,
                          variable='suppression_index'):

    if not cmi_groups or not suppression_groups:
        print("No CMI or suppression index data available to plot representative traces.")
        return

    excel_dict = {}

    n_groups = len(groups_id)
    fig, ax = plt.subplots(2, n_groups, figsize=(7 * n_groups, 10), squeeze=False)

    for i, group in enumerate(groups_id.keys()):
        id_group = groups_id[group]

        if variable == 'suppression_index':
            cmi = suppression_groups[id_group]
        elif variable == 'CMI':
            cmi = cmi_groups[id_group]
        else:
            raise ValueError(f"Unknown variable: {variable}")

        # Compute median
        print("CMI min:", np.min(cmi))
        print("CMI max:", np.max(cmi))
        print("CMI median:", np.median(cmi))
        print("Negative CMI:", np.sum(cmi < 0))
        print("Positive CMI:", np.sum(cmi > 0))
        median = np.median(cmi)
        print(f"Group {group}: median {variable} = {median:.2f}")

        # Select traces within ±0.04 around median + 0.04
        mask = np.where(np.abs(cmi - median) <= 0.04)[0]

        if len(mask) == 0:
            print(f"No traces within ±0.04 of median for group {group}. Using closest value instead.")
            mask = [np.argmin(np.abs(cmi - median))]

        candidate_ids = mask

        # Compute baseline noise for each candidate trace
        noise_values = []
        baseline_len = int(1 * frame_rate)

        for idx in candidate_ids:
            noise_per_protocol = []

            for protocol in sub_protocols:
                trace = individual_groups[id_group][protocol][idx]
                noise_per_protocol.append(np.std(trace[:baseline_len]))

            noise_values.append(np.mean(noise_per_protocol))

        # Representative = least noisy trace
        cmi_id = candidate_ids[np.argmin(noise_values)]
        rep_cmi = cmi[cmi_id]

        indiv_traces = individual_groups[id_group]
        rep_trace = {
            protocol: indiv_traces[protocol][cmi_id]
            for protocol in sub_protocols
        }

        max_group = np.max([
            np.percentile(rep_trace[protocol], 95)
            for protocol in sub_protocols
        ])

        # Get minimum length among all protocols
        min_len = min(len(trace) for trace in rep_trace.values())

        # Generate time vector
        time = np.linspace(0, min_len, min_len) / frame_rate - 1

        if "Time (s)" not in excel_dict:
            excel_dict["Time (s)"] = time

        for protocol in sub_protocols:
            col_name = f"_{group}_{protocol}_representative"
            excel_dict[col_name] = rep_trace[protocol][:min_len] / max_group

            ax[0, i].plot(
                time,
                gaussian_filter1d(rep_trace[protocol][:min_len] / max_group, sigma=1),
                color='skyblue' if protocol == sub_protocols[0] else 'orange',
                label=f"{group} {protocol}",
                lw=2
            )

        ax[0, i].legend()
        ax[0, i].set_title(f"{group}")
        ax[0, i].set_ylabel(f"{attr} normalized to the highest response")
        ax[0, i].set_xlabel("Time (s)")

        ax[0, i].text(
            0.7, 0.02,
            f"Representative {variable} = {rep_cmi:.2f}",
            transform=ax[0, i].transAxes,
            fontsize=9,
            ha='right',
            va='bottom',
            bbox=dict(
                boxstyle="round,pad=0.3",
                facecolor="white",
                alpha=0.7,
                edgecolor="none"
            )
        )

        magnitudes = [
            magnitude_groups[id_group][protocol][cmi_id]
            for protocol in sub_protocols
        ]

        ax[1, i].bar(
            sub_protocols,
            magnitudes / np.max(magnitudes),
            color=['skyblue', 'orange'],
            width=0.3
        )

        ax[1, i].set_ylabel(
            f"Response magnitude ({attr}) normalized to the highest response"
        )
        ax[1, i].set_title(f"{group} - Response magnitudes")

    plt.tight_layout()

    fig.savefig(
        os.path.join(save_path, f"{fig_name}_representative_traces_{variable}_{attr}.jpeg"),
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    # Save to Excel
    df = pd.DataFrame(excel_dict)

    df.to_excel(
        os.path.join(save_path, f"{fig_name}_representative_traces_{variable}_{attr}.xlsx"),
        index=False
    )

    

def representative_traces_joint(frame_rate,
                                                            suppression_groups,
                                                            cmi_groups,
                                                            magnitude_groups,
                                                            groups_id,
                                                            individual_groups,
                                                            sub_protocols,
                                                            attr,
                                                            save_path,
                                                            fig_name):
    
    if not cmi_groups or not suppression_groups:
        print("No CMI or suppression index data available.")
        return

    excel_dict = {}
    fig, ax = plt.subplots(2, len(groups_id), figsize=(14, 8))
    baseline_len = int(1 * frame_rate)

    center_protocol = sub_protocols[0]  # normalize everything to this

    for i, group in enumerate(groups_id.keys()):
        id_group = groups_id[group]

        SI = suppression_groups[id_group]
        CMI = cmi_groups[id_group]

        median_SI = np.median(SI)
        median_CMI = np.median(CMI)

        # --- Compute Euclidean distance to joint median ---
        distances = np.sqrt((SI - median_SI)**2 + (CMI - median_CMI)**2)

        # Consider top 5% closest ROIs
        threshold = np.percentile(distances, 5)
        candidate_ids = np.where(distances <= threshold)[0]
        if len(candidate_ids) == 0:
            candidate_ids = [np.argmin(distances)]

        # --- Select least noisy among candidates ---
        noise_values = []
        for idx in candidate_ids:
            noise_per_protocol = []
            for protocol in sub_protocols:
                trace = individual_groups[id_group][protocol][idx]
                #noise_per_protocol.append(np.std(trace[:baseline_len]))
                baseline_std = np.std(trace[:baseline_len])
                response_amp = np.percentile(trace, 95) - np.mean(trace[:baseline_len])
                snr = response_amp / baseline_std if baseline_std > 0 else 0
                noise_per_protocol.append(snr)
            noise_values.append(np.mean(noise_per_protocol))

        rep_idx = candidate_ids[np.argmin(noise_values)]
        rep_SI = SI[rep_idx]
        rep_CMI = CMI[rep_idx]

        rep_trace = {protocol: individual_groups[id_group][protocol][rep_idx]
                     for protocol in sub_protocols}

        # --- Normalize by center protocol ---
        center_max = np.percentile(rep_trace[center_protocol], 95)
        min_len = min(len(t) for t in rep_trace.values())
        time = np.linspace(0, min_len, min_len) / frame_rate - 1

        if "Time (s)" not in excel_dict:
            excel_dict["Time (s)"] = time

        for protocol in sub_protocols:
            normalized = rep_trace[protocol][:min_len] / center_max
            excel_dict[f"{group}_{protocol}_representative"] = normalized

            ax[0, i].plot(
                time,
                gaussian_filter1d(normalized, sigma=1),
                lw=2,
                label=protocol
            )

        ax[0, i].set_title(f"{group} — Representative ROI")
        ax[0, i].set_ylabel(f"{attr} normalized to {center_protocol}")
        ax[0, i].set_xlabel("Time (s)")
        ax[0, i].legend()

        ax[0, i].text(
            0.98, 0.02,
            f"SI = {rep_SI:.2f}, CMI = {rep_CMI:.2f}",
            transform=ax[0, i].transAxes,
            ha='right', va='bottom',
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7)
        )

        # --- Bar plot of magnitudes, normalized by center protocol ---
        center_mag = magnitude_groups[id_group][center_protocol][rep_idx]
        magnitudes = [magnitude_groups[id_group][protocol][rep_idx] / center_mag
                      for protocol in sub_protocols]

        ax[1, i].bar([protocol for protocol in sub_protocols],
                     magnitudes,
                     color=['skyblue', 'orange'], width=0.3)
        ax[1, i].set_ylabel(f"Response magnitude ({attr}) normalized to {center_protocol}")
        ax[1, i].set_title(f"{group} — Response magnitudes")

    plt.tight_layout()
    fig.savefig(
        os.path.join(save_path,
                     f"{fig_name}_representative_traces_joint_least_noisy_center_protocol_{attr}.jpeg"),
        dpi=300,
        bbox_inches='tight'
    )
    plt.show()

    df = pd.DataFrame(excel_dict)
    df.to_excel(
        os.path.join(save_path,
                     f"{fig_name}_representative_traces_joint_least_noisy_center_protocol_{attr}.xlsx"),
        index=False
    )




def plot_cdf_magnitudes(groups_id, magnitude_groups, sub_protocols, attr, magnitude_method, file_name, save_path):
    """
    Plots CDFs of neuron response magnitudes for each protocol
    and runs pairwise statistical comparisons.

    Parameters:
    - magnitude: dict, keys are protocol names, values are lists of magnitudes
    - protocols: list of protocols to include
    - attr: string, how fluorescence is measured (e.g., 'z_score' or 'dFoF0-baseline')
    - file_name: string, base name for the saved figure
    - save_path: string, folder where to save the figure
    - get_valid: bool, if True, only responsive neurons were used (affects title and filename)"""
    groups = list(groups_id.keys())
    fname = f"cdf_{file_name}_{attr}_responsiveNeurons.png"
    title = f'Cumulative distribution of neuron response magnitudes ({attr})\n(Responsive neurons)'
    plt.figure(figsize=(6, 6))
    palette = ['orange', 'skyblue', 'green', 'red', 'purple']
    colors = {group: palette[i % len(palette)] for i, group in enumerate(groups)}
    stats_text = []
    if len(sub_protocols) > 1:
        print(f"Cannot plot CDFs for more than 1 protocol. Please select 1 protocol to compare WT and KOs.")
        return None
    else:
        protocol = sub_protocols[0] 
    
        for group in groups_id.keys():
            group_idx = groups_id[group]

        # Check data availability
            if protocol not in list(magnitude_groups[group_idx].keys()):
                print(f"Protocol '{protocol}' not found in magnitude data for group '{group}'. Skipping.")
                continue
            magnitude = magnitude_groups[groups_id[group]][protocol]

            # Plot CDF
            data = np.array(magnitude)
            data_sorted = np.sort(data)
            cdf = np.arange(1, len(data_sorted) + 1) / len(data_sorted)
            plt.plot(data_sorted, cdf, label=f"{group} {protocol}", color=colors[group], lw=2)
        if len(groups) == 2:
            # Perform statistical test (pairwise Mann–Whitney U)
            p = mannwhitneyu(magnitude_groups[0][protocol], magnitude_groups[1][protocol], alternative='two-sided').pvalue
            # Put text in bottom-right corner of the axes
            plt.text(0.95, 0.05,  # relative position in axes coords
                f"p = {p:.3e}",
                transform=plt.gca().transAxes,
                fontsize=10,
                ha='right', va='bottom',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7, edgecolor="none"))
            # Add stats text on the plot
            y_pos = 0.95
            for line in stats_text:
                plt.text(1.05, y_pos, line, transform=plt.gca().transAxes, fontsize=8, va='top')
                y_pos -= 0.05

        # Styling
        plt.xlabel(f'Response magnitude ({magnitude_method})')
        plt.ylabel('Cumulative probability')
        plt.title(title)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # Save
        plt.savefig(os.path.join(save_path, fname), dpi=300)
        plt.show()


def perc_pref_contrast(groups_id, mag_per_session, sub_protocols, attr, fig_name, save_path):
    """
    Plot mean ± SEM of % neurons preferring each contrast across sessions for each group.
    """
    # Compute per-session percentages
    preferred_contrasts = preferred_contrast(groups_id, mag_per_session, sub_protocols)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    width = 0.35
    x = np.arange(len(sub_protocols))

    for i, group in enumerate(groups_id.keys()):
        means, sems = [], []
        for protocol in sub_protocols:
            # preferred_contrasts[group][protocol] = list of percentages per session
            session_values = np.array(preferred_contrasts[group][protocol])
            means.append(np.mean(session_values))
            sems.append(stats.sem(session_values))
        
        ax.bar(x + i * width, means, width, yerr=sems, capsize=5, label=group)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(sub_protocols)
    ax.set_ylabel('Percentage of Neurons (%)')
    ax.set_title(f'Preferred Contrast Distribution ({attr})')
    ax.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(save_path, f"{fig_name}_preferred_contrast_{attr}.jpeg"), dpi=300)
    plt.show()

    # ---------------- Save per-session percentages to Excel ----------------
    excel_path = os.path.join(save_path, f"{fig_name}_preferred_contrast_{attr}.xlsx")
    with pd.ExcelWriter(excel_path) as writer:
        for group in groups_id.keys():
            # Build DataFrame: rows = sessions, columns = protocols
            n_sessions = len(preferred_contrasts[group][sub_protocols[0]])
            data = {protocol: preferred_contrasts[group][protocol] for protocol in sub_protocols}
            df = pd.DataFrame(data)
            df.index.name = 'Session'
            df.to_excel(writer, sheet_name=group)



def bubble_pref_contrast_size(pref_contrast, pref_size, contrasts, sizes, group_name):
    """
    Create a bubble plot: x=preferred contrast, y=preferred size, bubble size=% neurons.
    
    Arguments:
        pref_contrast[group][session_idx] = array of preferred contrasts per neuron
        pref_size[group][session_idx] = array of preferred sizes per neuron
        contrasts = list of contrast values
        sizes = list of size values
        group_name = string
    """
    # Concatenate all sessions
    all_pref_c = np.concatenate(pref_contrast[group_name])
    all_pref_s = np.concatenate(pref_size[group_name])
    
    # Initialize counts array
    counts = np.zeros((len(contrasts), len(sizes)))
    
    # Fill counts
    for i, c in enumerate(contrasts):
        for j, s in enumerate(sizes):
            counts[i,j] = np.sum((all_pref_c == c) & (all_pref_s == s))
    
    # Convert counts to percentages
    counts_pct = 100 * counts / len(all_pref_c)
    
    # Flatten arrays for plotting
    x = np.repeat(contrasts, len(sizes))
    y = np.tile(sizes, len(contrasts))
    s = counts_pct.flatten() * 10  # scale bubble size (adjust factor for visibility)
    
    plt.figure(figsize=(6,5))
    plt.scatter(x, y, s=s, alpha=0.6, edgecolor='k')
    plt.xlabel('Preferred contrast')
    plt.ylabel('Preferred size (deg)')
    plt.title(f'{group_name}: preferred size vs contrast (bubble size=% neurons)')
    plt.grid(True)
    plt.show()



def plot_ssi_bubble_WT_KO(pref_contrast, pref_size, ssi, contrasts, sizes, group_names):
    """
    Bubble plot comparing WT and KO:
    - X-axis: preferred contrast
    - Y-axis: preferred size
    - Bubble size: number of neurons in each contrast x size bin
    - Bubble color: mean SSI in that bin
    
    Arguments:
        pref_contrast: dict[group] = array of preferred contrasts (all neurons across sessions)
        pref_size: dict[group] = array of preferred sizes
        ssi: dict[group] = array of SSI per neuron
        contrasts: list of contrast values
        sizes: list of size values
        group_names: list of two group names, e.g., ['WT','KO']
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    
    # Determine global min/max for color scale
    all_ssi = np.concatenate([ssi[g] for g in group_names])
    vmin, vmax = np.min(all_ssi), np.max(all_ssi)
    
    # Determine max bubble size for scaling
    max_count = 0
    for g in group_names:
        for c in contrasts:
            for s in sizes:
                mask = (pref_contrast[g] == c) & (pref_size[g] == s)
                max_count = max(max_count, np.sum(mask))
    
    for ax, g in zip(axes, group_names):
        x_vals, y_vals, s_vals, c_vals = [], [], [], []

        for c in contrasts:
            for s in sizes:
                mask = (pref_contrast[g] == c) & (pref_size[g] == s)
                n = np.sum(mask)
                if n > 0:
                    x_vals.append(c)
                    y_vals.append(s)
                    s_vals.append(200 * n / max_count)  # scale bubble size relative to max_count
                    c_vals.append(np.mean(ssi[g][mask]))  # bubble color = mean SSI
        
        sc = ax.scatter(x_vals, y_vals, s=s_vals, c=c_vals, cmap='viridis', edgecolor='k', alpha=0.8)
        ax.set_title(f'{g} neurons')
        ax.set_xlabel('Preferred contrast')
        ax.set_ylabel('Preferred size (deg)')
        ax.grid(True)
    
    # Colorbar for SSI
    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label('Mean SSI')
    
    plt.suptitle('Surround Suppression Index (SSI) vs Preferred Contrast & Size')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()



def plot_ssi_vs_prefcontrast(pref_contrast, ssi, group_names, contrasts, save_path):
    """
    Plot mean ± SEM of SSI for each preferred contrast, with a connecting line for each group.
    
    """
    plt.figure(figsize=(7,6))
    colors = ['blue', 'red']
    excel_dict = {}

    for g, color in zip(group_names, colors):
        means = []
        sems = []

        for c in contrasts:
            col_name = f'SSI_{g}_prefContrast_{c}'
            excel_dict[col_name] = []  
            mask = pref_contrast[g] == c
            if np.any(mask):
                means.append(np.mean(ssi[g][mask]))
                excel_dict[col_name].extend(ssi[g][mask].tolist())
                sems.append(np.std(ssi[g][mask]) / np.sqrt(np.sum(mask)))
            else:
                means.append(np.nan)
                sems.append(np.nan)

        plt.errorbar(contrasts, means, yerr=sems, fmt='-o', color=color, capsize=4, label=g)

    plt.xlabel('Preferred contrast')
    plt.ylabel('SSI')
    plt.title('Mean SSI ± SEM vs Preferred Contrast')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, f"ssi_prefcontrast_{group_names[0]}_vs_{group_names[1]}.jpeg"), dpi=300)
    plt.show()

    max_len = max(len(v) for v in excel_dict.values())

    for k, v in excel_dict.items():
        if len(v) < max_len:
            v.extend([np.nan] * (max_len - len(v)))
    df = pd.DataFrame(excel_dict)
    excel_path = os.path.join(save_path, f"{fig_name}_ssi_prefcontrast.xlsx")
    df.to_excel(excel_path, index=False)

def save_ssi_to_excel(ssi_all_contrasts, contrasts, save_path):
    """
    Save SSI per neuron for each contrast to an Excel file.
    
    Args:
        ssi_all_contrasts: dict, keys = group names, values = arrays (n_neurons x n_contrasts)
        contrasts: list of contrast values corresponding to columns
        save_path: str, full path including filename where Excel file will be saved
    """
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        for group, ssi_array in ssi_all_contrasts.items():
            # Create DataFrame: rows=neurons, columns=contrasts
            df = pd.DataFrame(ssi_array, columns=[f"Contrast_{c}" for c in contrasts])
            # Write to sheet named after the group
            df.to_excel(writer, sheet_name=group, index=False)
    print(f"Excel file saved at: {save_path}")


def plot_adaptation_index(sub_protocols, groups_id, mag_trial_indiv, attr, fig_name, save_path, first=3, last=3):
    groups = list(groups_id.keys())
    print(mag_trial_indiv.keys())
    AI = adaptation_index(sub_protocols, groups_id, mag_trial_indiv, first, last)
    for protocol in sub_protocols: 
        list1 = AI[groups[0]][protocol]
        list2 = AI[groups[1]][protocol]
        
        histplot(
            list1=list1,
            list2=list2,
            groups=groups,
            save_path=save_path,
            fig_name=f"{fig_name}_{protocol}",
            attr=attr,
            variable="AI"
        )
    


    
if __name__ == "__main__":

    #-----------------------INPUTS-----------------------#

    excel_sheet_path = r"Y:\raw-imaging\Nathan\Nathan_sessions_visualpipe_PYR.xlsx"
    save_path = r"Z:\raw-imaging\Nathan\PYR\Visualpipe_postanalysis\size-tuning-log\Analysis"
    
    #Will be included in all names of saved figures
    fig_name = 'size-tuning-fitted'

    #Name of the physion protocol to analyze (e.g. 'surround-mod', 'visual-survey'...)
    protocol_name = "size-tuning-protocol-log"

    # Write the protocols you want to plot 
    sub_protocols = ['size-tuning-contrast-log-5-0.05', 'size-tuning-contrast-log-5-0.11', 'size-tuning-contrast-log-5-0.22','size-tuning-contrast-log-5-0.47','size-tuning-contrast-log-5-1.0',
        'size-tuning-contrast-log-10-0.05', 'size-tuning-contrast-log-10-0.11', 'size-tuning-contrast-log-10-0.22','size-tuning-contrast-log-10-0.47','size-tuning-contrast-log-10-1.0',
        'size-tuning-contrast-log-15-0.05', 'size-tuning-contrast-log-15-0.11', 'size-tuning-contrast-log-15-0.22','size-tuning-contrast-log-15-0.47','size-tuning-contrast-log-15-1.0',
        'size-tuning-contrast-log-20-0.05', 'size-tuning-contrast-log-20-0.11', 'size-tuning-contrast-log-20-0.22','size-tuning-contrast-log-20-0.47','size-tuning-contrast-log-20-1.0',
        'size-tuning-contrast-log-25-0.05', 'size-tuning-contrast-log-25-0.11', 'size-tuning-contrast-log-25-0.22','size-tuning-contrast-log-25-0.47','size-tuning-contrast-log-25-1.0',
        'size-tuning-contrast-log-30-0.05', 'size-tuning-contrast-log-30-0.11', 'size-tuning-contrast-log-30-0.22','size-tuning-contrast-log-30-0.47','size-tuning-contrast-log-30-1.0',
        'size-tuning-contrast-log-35-0.05', 'size-tuning-contrast-log-35-0.11', 'size-tuning-contrast-log-35-0.22','size-tuning-contrast-log-35-0.47','size-tuning-contrast-log-35-1.0',
        'size-tuning-contrast-log-40-0.05', 'size-tuning-contrast-log-40-0.11', 'size-tuning-contrast-log-40-0.22','size-tuning-contrast-log-40-0.47','size-tuning-contrast-log-40-1.0']
       # 'any'  -> neurons responsive to at least one protocol in any group
       # 'only' -> neurons exclusive to a specific group (provide group_name)
       # 'and'  -> neurons shared between groups
    selection_method = 'any'
    # For the methods 'only' and 'any': you should put the key of the group of protocols you are interested in from valid_sub_protocols. If you want to use method 'and', put None
    group_name = 'center'
    # Dict of protocol(s) used to select responsive neurons. 
    valid_sub_protocols = {'center': ['size-tuning-contrast-log-5-0.05', 'size-tuning-contrast-log-5-0.11', 'size-tuning-contrast-log-5-0.22','size-tuning-contrast-log-5-0.47','size-tuning-contrast-log-5-1.0',
        'size-tuning-contrast-log-10-0.05', 'size-tuning-contrast-log-10-0.11', 'size-tuning-contrast-log-10-0.22','size-tuning-contrast-log-10-0.47','size-tuning-contrast-log-10-1.0',
        'size-tuning-contrast-log-15-0.05', 'size-tuning-contrast-log-15-0.11', 'size-tuning-contrast-log-15-0.22','size-tuning-contrast-log-15-0.47','size-tuning-contrast-log-15-1.0',
        'size-tuning-contrast-log-20-0.05', 'size-tuning-contrast-log-20-0.11', 'size-tuning-contrast-log-20-0.22','size-tuning-contrast-log-20-0.47','size-tuning-contrast-log-20-1.0',
        'size-tuning-contrast-log-25-0.05', 'size-tuning-contrast-log-25-0.11', 'size-tuning-contrast-log-25-0.22','size-tuning-contrast-log-25-0.47','size-tuning-contrast-log-25-1.0',
        'size-tuning-contrast-log-30-0.05', 'size-tuning-contrast-log-30-0.11', 'size-tuning-contrast-log-30-0.22','size-tuning-contrast-log-30-0.47','size-tuning-contrast-log-30-1.0',
        'size-tuning-contrast-log-35-0.05', 'size-tuning-contrast-log-35-0.11', 'size-tuning-contrast-log-35-0.22','size-tuning-contrast-log-35-0.47','size-tuning-contrast-log-35-1.0',
        'size-tuning-contrast-log-40-0.05', 'size-tuning-contrast-log-40-0.11', 'size-tuning-contrast-log-40-0.22','size-tuning-contrast-log-40-0.47','size-tuning-contrast-log-40-1.0']} 
    # Example of correct valid_sub_protocols {'looming': ['looming-stim-log-0.0', 'looming-stim-log-0.1', 'looming-stim-log-0.4','looming-stim-log-1.0']} 
    '''quick-spatial-mapping-center', 'quick-spatial-mapping-left', 'quick-spatial-mapping-right',
        'quick-spatial-mapping-up', 'quick-spatial-mapping-down',
        'quick-spatial-mapping-up-left', 'quick-spatial-mapping-up-right',
        'quick-spatial-mapping-down-left', 'quick-spatial-mapping-down-right'''
    'black-sweeping-log-0.0', 'black-sweeping-log-0.1', 'black-sweeping-log-0.4','black-sweeping-log-1.0'
    'white-sweeping-log-0.0', 'white-sweeping-log-0.1', 'white-sweeping-log-0.4','white-sweeping-log-1.0', 'black-sweeping-log-0.0', 'black-sweeping-log-0.1', 'black-sweeping-log-0.4','black-sweeping-log-1.0'
    'looming-stim-log-0.0', 'looming-stim-log-0.1', 'looming-stim-log-0.4','looming-stim-log-1.0'
    'black-sweeping-log-0.0', 'black-sweeping-log-0.1', 'black-sweeping-log-0.4','black-sweeping-log-1.0'
    'dimming-circle-log-0.0', 'dimming-circle-log-0.1', 'dimming-circle-log-0.4','dimming-circle-log-1.0'
    'size-tuning-contrast-log-5-0.05', 'size-tuning-contrast-log-5-0.11', 'size-tuning-contrast-log-5-0.22','size-tuning-contrast-log-5-0.47','size-tuning-contrast-log-5-1.0',
    'size-tuning-contrast-log-10-0.05', 'size-tuning-contrast-log-10-0.11', 'size-tuning-contrast-log-10-0.22','size-tuning-contrast-log-10-0.47','size-tuning-contrast-log-10-1.0',
    'size-tuning-contrast-log-15-0.05', 'size-tuning-contrast-log-15-0.11', 'size-tuning-contrast-log-15-0.22','size-tuning-contrast-log-15-0.47','size-tuning-contrast-log-15-1.0',
    'size-tuning-contrast-log-20-0.05', 'size-tuning-contrast-log-20-0.11', 'size-tuning-contrast-log-20-0.22','size-tuning-contrast-log-20-0.47','size-tuning-contrast-log-20-1.0',
    'size-tuning-contrast-log-25-0.05', 'size-tuning-contrast-log-25-0.11', 'size-tuning-contrast-log-25-0.22','size-tuning-contrast-log-25-0.47','size-tuning-contrast-log-25-1.0',
    'size-tuning-contrast-log-30-0.05', 'size-tuning-contrast-log-30-0.11', 'size-tuning-contrast-log-30-0.22','size-tuning-contrast-log-30-0.47','size-tuning-contrast-log-30-1.0',
    'size-tuning-contrast-log-35-0.05', 'size-tuning-contrast-log-35-0.11', 'size-tuning-contrast-log-35-0.22','size-tuning-contrast-log-35-0.47','size-tuning-contrast-log-35-1.0',
    'size-tuning-contrast-log-40-0.05', 'size-tuning-contrast-log-40-0.11', 'size-tuning-contrast-log-40-0.22','size-tuning-contrast-log-40-0.47','size-tuning-contrast-log-40-1.0'


    #Frame rate
    frame_rate = 30

    #dt_prestim: duration of the baseline period before stimulus onset (in seconds)
    dt_prestim = 1

    # Decide if you want to plot the dFoF0 baseline substraced or the z-scores
    attr = 'z_scores'  # 'dFoF0-baseline' or 'z_scores'

    # Decide if you want to only keep neurons that are centered
    get_centered = True  # True or False

    #Decide if you want to plot green only neurons, or red-green ones
    color_ch = None  # 'green-only' or 'red-green'. None if you don't have a red image

    # Decide on the way to calculate the amplitude of response
    magnitude_method = 'mean' #'auc', 'peak' or 'filtered_peak', 'mean'


    #----------------------------------------------------#
    df = utils.load_excel_sheet(excel_sheet_path, protocol_name)

    groups_id = {'WT': 0, 'KO': 1}  # keys are group names, e.g 'WT': 0, 'KO': 1

    suppression_groups, magnitude_groups, stim_groups, nb_neurons, avg_groups, sem_groups, cmi_groups, ITI_groups, proportions_groups, individual_groups, perTrials_groups, mag_trials, sem_trials, mag_per_session, mag_trial_indiv = process_group(df, groups_id, attr, valid_sub_protocols, sub_protocols, protocol_name, selection_method, group_name, frame_rate, magnitude_method, get_centered, plot=False, red_ch = color_ch, direction = 'max') 
    
    norm_protocols= ['size-tuning-contrast-log-5-0.05', 'size-tuning-contrast-log-5-0.11', 'size-tuning-contrast-log-5-0.22','size-tuning-contrast-log-5-0.47','size-tuning-contrast-log-5-1.0',
    'size-tuning-contrast-log-10-0.05', 'size-tuning-contrast-log-10-0.11', 'size-tuning-contrast-log-10-0.22','size-tuning-contrast-log-10-0.47','size-tuning-contrast-log-10-1.0',
    'size-tuning-contrast-log-15-0.05', 'size-tuning-contrast-log-15-0.11', 'size-tuning-contrast-log-15-0.22','size-tuning-contrast-log-15-0.47','size-tuning-contrast-log-15-1.0',
    'size-tuning-contrast-log-20-0.05', 'size-tuning-contrast-log-20-0.11', 'size-tuning-contrast-log-20-0.22','size-tuning-contrast-log-20-0.47','size-tuning-contrast-log-20-1.0',
    'size-tuning-contrast-log-25-0.05', 'size-tuning-contrast-log-25-0.11', 'size-tuning-contrast-log-25-0.22','size-tuning-contrast-log-25-0.47','size-tuning-contrast-log-25-1.0',
    'size-tuning-contrast-log-30-0.05', 'size-tuning-contrast-log-30-0.11', 'size-tuning-contrast-log-30-0.22','size-tuning-contrast-log-30-0.47','size-tuning-contrast-log-30-1.0',
    'size-tuning-contrast-log-35-0.05', 'size-tuning-contrast-log-35-0.11', 'size-tuning-contrast-log-35-0.22','size-tuning-contrast-log-35-0.47','size-tuning-contrast-log-35-1.0',
    'size-tuning-contrast-log-40-0.05', 'size-tuning-contrast-log-40-0.11', 'size-tuning-contrast-log-40-0.22','size-tuning-contrast-log-40-0.47','size-tuning-contrast-log-40-1.0']  #Protocols to use for normalization of magnitudes
    magnitude_groups = normalize_magnitudes(groups_id, sub_protocols, magnitude_groups, norm_protocols = norm_protocols) #Uncomment if you want to normalize magnitudes by specific protocols (will take the max of the magnitude of protocols in norm_protocols)
    #representative_traces(frame_rate, suppression_groups, cmi_groups, magnitude_groups, groups_id,
    #                      individual_groups, sub_protocols, attr, save_path, fig_name, variable="CMI")
    #representative_traces_joint(frame_rate, suppression_groups, cmi_groups, magnitude_groups, groups_id,
    #                            individual_groups, sub_protocols, attr, save_path, fig_name)

    
     #-------------------Call the functions to process and plot the data-------------------#

    #XY plot of the magnitudes of the responses to the two protocols
    XY_magnitudes(groups_id, magnitude_groups, sub_protocols, valid_sub_protocols, save_path, attr)
    # Plot the % of responsive neurons per session
    plot_perc_responsive(groups_id, proportions_groups, save_path, fig_name)
    # Plot the average response during the stim period per session
    #plot_avg_session(groups_id, stim_groups, attr, save_path, fig_name, sub_protocols)
    # Plot the average z-scores or dFoF0-baseline trace for responsive neurons
    graph_averages(frame_rate, groups_id, fig_name, attr, save_path, sub_protocols, valid_sub_protocols, avg_groups, sem_groups, nb_neurons)
    #plot the distribution of CMI 
    if len(sub_protocols) == 2 and "surround" in protocol_name:
        histplot(cmi_groups[0], None, list(groups_id.keys()), save_path, fig_name, attr, variable = "CMI")
    #plot the distribution of suppression index
    """if len(sub_protocols) == 2:
        histplot(suppression_groups[0], None, list(groups_id.keys()), save_path, fig_name, attr, variable="suppression_index")"""
    """if len(list(groups_id.keys())) == 2 and len(sub_protocols) == 3 and "surround" in protocol_name:
        histplot(ITI_groups[0], ITI_groups[1], list(groups_id.keys()), save_path, fig_name, attr, variable = "ITI")"""
    # Plot CDFs of neuron response magnitudes comparing groups
    #plot_cdf_magnitudes(groups_id, magnitude_groups, sub_protocols, attr, magnitude_method, fig_name, save_path) 
    #plot_per_trial(groups_id, nb_neurons, perTrials_groups, sub_protocols, frame_rate, dt_prestim, fig_name, attr, save_path)
    #magnitude_per_trial(fig_name, save_path, nb_neurons, mag_trials, sem_trials, sub_protocols, groups_id)
    #mean_mag_per_protocol(groups_id, magnitude_groups, sub_protocols, save_path, fig_name, attr)
    #plot_MI_control(groups_id, magnitude_groups, sub_protocols, save_path, fig_name, attr, contrasts=[0.05, 0.14, 0.37, 1.0])
    #perc_pref_contrast(groups_id, mag_per_session, sub_protocols, attr, fig_name, save_path)
    #plot_adaptation_index(sub_protocols, groups_id, mag_trial_indiv, attr, fig_name, save_path, first=3, last=3)

    #plot_protocol_overlap(groups_id, df, valid_sub_protocols, save_path, fig_name)


    """#Uncomment if you analyze a size-tuning protocol and want to preferred contrast and size
    # Reshape and normalize
    reshaped, contrasts, sizes = reshape_mag_per_session(mag_per_session, sub_protocols, groups_id)

    # Compute preferred contrast, size, and percentages
    pref_contrast, pref_size, pref_contrast_pct, pref_size_pct, ssi, ssi_all_contrasts = preferred_contrast_size_ssi(reshaped, contrasts, sizes)


    export_pref_pct_to_excel(pref_contrast_pct, pref_size_pct, contrasts, sizes, groups_id, save_path)
    
    #for group_name in groups_id.keys():
        #bubble_pref_contrast_size(pref_contrast, pref_size, contrasts, sizes, group_name)

    histplot(list1=ssi['WT'],
        list2=ssi['KO'],
        groups=['WT', 'KO'],
        save_path=save_path,
        fig_name=f"{fig_name}_preferred_contrast",
        attr=attr,
        variable="suppression_index")
    

    plot_ssi_bubble_WT_KO(pref_contrast, pref_size, ssi, contrasts, sizes, list(groups_id.keys()))
    plot_ssi_vs_prefcontrast(pref_contrast, ssi, list(groups_id.keys()), contrasts, save_path)
    path = os.path.join(save_path, "ssi_per_contrast.xlsx")
    save_ssi_to_excel(ssi_all_contrasts, contrasts, path) """

sizes = [10, 20, 30, 40, 50, 60, 70, 80]
contrasts = [0.05, 0.11, 0.22, 0.47, 1.0]
pattern = r"size-tuning-contrast-log-(?P<size>[\d.]+)-(?P<contrast>[\d.]+)$"
protocol_map = dog.protocol_map_from_names(sub_protocols, pattern)
protocol_map = {p: (2 * r, c) for p, (r, c) in protocol_map.items()}
print(len(protocol_map))   # should be 40

trial_cubes, all_fits = {}, []
for key in groups_id.keys():                     # e.g. "WT", "KO"
    trial_cubes[key] = dog.build_trial_cube(mag_trial_indiv[key], protocol_map,
                                            sizes, contrasts)
    print(f"{key}: {trial_cubes[key].shape[0]} neurons")
    all_fits.append(dog.fit_population(trial_cubes[key], sizes, contrasts,
                                       fit_baseline=False, r2_min=0.3, alpha=0.05,
                                       peak_factor=1.5, group=key, clip_ssi=False))
fits = pd.concat(all_fits, ignore_index=True)
dog.save_fits_excel(fits, os.path.join(save_path, f"{fig_name}_DoG_fits_{attr}.xlsx"), sizes)

# Plot one neuron from each group, with its own group's single trials
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, key in zip(axes, groups_id.keys()):
    dog.plot_neuron_fits(fits, neuron=0, sizes=sizes, contrasts=contrasts,
                         group=key, ax=ax, trial_cube=trial_cubes[key])
plt.tight_layout()
fig.savefig(os.path.join(save_path, f"{fig_name}_DoG_example_neurons_{attr}.jpeg"), dpi=300)
plt.show()

sel = dog.plot_near_threshold(fits, sizes, contrasts, trial_cubes=trial_cubes,
                              r2_threshold=0.3, n=10,
                              save_path=os.path.join(save_path, f"{fig_name}_fits_near_R2_threshold.jpeg"))
plt.show()
print(sel[["group", "neuron", "contrast", "r2", "p_tuning", "status", "SSI"]])
