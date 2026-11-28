import os
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import scipy.io.wavfile as sci_wav
import matplotlib.pyplot as plt

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent if script_dir.name == 'scripts' else script_dir
figures_dir = project_root / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)

base_dir = Path(os.path.expanduser('~/.cache/kagglehub/datasets/mmoreaux/audio-cats-and-dogs/versions/5'))
dataset_path = base_dir / 'cats_dogs' if (base_dir / 'cats_dogs').exists() else base_dir
df = pd.read_csv(base_dir / 'train_test_split.csv')

plt.rcParams['font.sans-serif'] = 'Helvetica'
plt.rcParams['axes.edgecolor'] = '#64748B'
plt.rcParams['axes.linewidth'] = 1.3

# ==============================================================================
# 1. Slide 5: Duration Imbalance Figure (Increased Height for Readability)
# ==============================================================================
records = []
for col in ['train_cat', 'train_dog', 'test_cat', 'test_dog']:
    label = 'Cat' if 'cat' in col else 'Dog'
    split = 'Train' if 'train' in col else 'Test'
    files = [str(x).strip() for x in df[col].dropna().tolist()]
    for f in files:
        fpath = dataset_path / f
        sr, sig = sci_wav.read(fpath)
        is_stereo = (sig.ndim == 2)
        sig_mono = sig.mean(axis=1) if is_stereo else sig
        dur = len(sig_mono) / sr
        records.append({'label': label, 'split': split, 'file': f, 'duration': dur})
eda_df = pd.DataFrame(records)

# Height increased from 5.2 to 6.2 for maximum vertical presence
fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.2), gridspec_kw={'width_ratios': [1.1, 1]})

cat_durs = eda_df[eda_df['label'] == 'Cat']['duration'].values
dog_durs = eda_df[eda_df['label'] == 'Dog']['duration'].values

# Boxplot
bp = axes[0].boxplot([cat_durs, dog_durs], tick_labels=['Cat (N=164)', 'Dog (N=113)'],
                     patch_artist=True, widths=0.48,
                     medianprops=dict(color='#0B1E42', lw=2.6),
                     boxprops=dict(lw=1.8), whiskerprops=dict(lw=1.8), capprops=dict(lw=1.8))
bp['boxes'][0].set_facecolor('#159E9C')
bp['boxes'][0].set_alpha(0.65)
bp['boxes'][1].set_facecolor('#C44745')
bp['boxes'][1].set_alpha(0.65)

# Mean diamond markers
axes[0].scatter([1, 2], [cat_durs.mean(), dog_durs.mean()], marker='D', color='#0B1E42', s=80, zorder=5, label='Mean')
axes[0].set_title('Clip Duration Distributions', fontsize=16, fontweight='bold', color='#0B1E42', pad=12)
axes[0].set_ylabel('Duration (seconds)', fontsize=14, fontweight='bold', color='#0B1E42')
axes[0].tick_params(axis='both', labelsize=12.5)
axes[0].grid(axis='y', alpha=0.35, linestyle='--')
axes[0].legend(loc='upper right', frameon=True, fontsize=12)
axes[0].text(1, 15.6, 'Median: 10.7 s\nIQR: 9.5 s', ha='center', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0].text(2, 14.2, 'Median: 3.9 s\nIQR: 4.2 s', ha='center', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0].set_ylim(0, 18.5)

# Total training duration bar chart
cat_train_dur = eda_df[(eda_df['label'] == 'Cat') & (eda_df['split'] == 'Train')]['duration'].sum()
dog_train_dur = eda_df[(eda_df['label'] == 'Dog') & (eda_df['split'] == 'Train')]['duration'].sum()

bars = axes[1].bar(['Cat (Train)', 'Dog (Train)'], [cat_train_dur, dog_train_dur],
                   color=['#159E9C', '#C44745'], alpha=0.75, width=0.48, edgecolor='#0B1E42', lw=1.8)
axes[1].set_title('Total Training Audio Duration', fontsize=16, fontweight='bold', color='#0B1E42', pad=12)
axes[1].set_ylabel('Total Duration (seconds)', fontsize=14, fontweight='bold', color='#0B1E42')
axes[1].tick_params(axis='both', labelsize=12.5)
axes[1].grid(axis='y', alpha=0.35, linestyle='--')
axes[1].set_ylim(0, 1180)

for bar, dur, n in zip(bars, [cat_train_dur, dog_train_dur], [115, 64]):
    axes[1].text(bar.get_x() + bar.get_width()/2, dur + 35, f'{dur:.1f} s\n({n} files)',
                 ha='center', va='bottom', fontsize=12.5, fontweight='bold', color='#0B1E42')

axes[1].text(0.5, 0.76, 'Imbalance Ratio:\n~ 3.0 : 1', transform=axes[1].transAxes,
             ha='center', va='center', fontsize=13.5, fontweight='bold', color='#0B1E42',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F8FAFC', edgecolor='#159E9C', lw=1.8))

plt.tight_layout()
plt.savefig(figures_dir / 'slide5_duration_imbalance.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide5_duration_imbalance.png', dpi=300, bbox_inches='tight')
plt.close()
print('Generated slide5_duration_imbalance.pdf with increased height')


# ==============================================================================
# 2. Slide 6: Acoustic Signatures (Increased Plot Size & Detail)
# ==============================================================================
def mel_filterbank_np(n_freqs, n_mels, sr=16000, f_min=20.0, f_max=8000.0):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.linspace(0, sr / 2, n_freqs)
    pts = mel2hz(np.linspace(hz2mel(f_min), hz2mel(f_max), n_mels + 2))
    slopes = pts[None, :] - freqs[:, None]
    down = -slopes[:, :-2] / np.diff(pts)[:-1]
    up = slopes[:, 2:] / np.diff(pts)[1:]
    return np.maximum(0, np.minimum(down, up)).astype(np.float32)

fb_np = mel_filterbank_np(257, 64)
win_hann = np.hanning(400)

def compute_logmel(sig):
    sig = sig / (np.max(np.abs(sig)) + 1e-7)
    frames = []
    for start in range(0, len(sig) - 400 + 1, 160):
        frame = sig[start:start+400] * win_hann
        fft_mag = np.abs(np.fft.rfft(frame, n=512))
        frames.append(fft_mag)
    if not frames:
        return np.zeros((64, 1))
    stft_mag = np.array(frames)
    mel_spec = np.dot(stft_mag, fb_np).T
    return np.log(np.maximum(mel_spec, 1e-5))

sr_c, sig_c = sci_wav.read(dataset_path / 'cat_54.wav')
if sig_c.ndim == 2: sig_c = sig_c.mean(axis=1)
sig_c = sig_c[:int(2.5 * sr_c)]

sr_d, sig_d = sci_wav.read(dataset_path / 'dog_barking_97.wav')
if sig_d.ndim == 2: sig_d = sig_d.mean(axis=1)
sig_d = sig_d[:int(2.5 * sr_d)]

mel_c = compute_logmel(sig_c)
mel_d = compute_logmel(sig_d)

# Increased canvas size from (10.8, 5.2) to (11.2, 5.8)
fig, axes = plt.subplots(2, 2, figsize=(11.2, 5.8), gridspec_kw={'height_ratios': [1, 1.3], 'width_ratios': [1, 1]})

t_c = np.linspace(0, len(sig_c)/sr_c, len(sig_c))
t_d = np.linspace(0, len(sig_d)/sr_d, len(sig_d))

# Top row: Waveforms
axes[0, 0].plot(t_c, sig_c / np.max(np.abs(sig_c)), color='#159E9C', lw=1.3)
axes[0, 0].set_title('Cat: cat_54.wav (Sustained Waveform)', fontsize=15, fontweight='bold', color='#0B1E42', pad=8)
axes[0, 0].set_ylabel('Norm. Amp', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[0, 0].tick_params(axis='both', labelsize=11.5)
axes[0, 0].grid(alpha=0.3, linestyle='--')

axes[0, 1].plot(t_d, sig_d / np.max(np.abs(sig_d)), color='#C44745', lw=1.3)
axes[0, 1].set_title('Dog: dog_barking_97.wav (Impulsive Bark)', fontsize=15, fontweight='bold', color='#0B1E42', pad=8)
axes[0, 1].set_ylabel('Norm. Amp', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[0, 1].tick_params(axis='both', labelsize=11.5)
axes[0, 1].grid(alpha=0.3, linestyle='--')

# Bottom row: Log-Mel Spectrograms
axes[1, 0].imshow(mel_c, origin='lower', aspect='auto', cmap='magma', extent=[0, len(sig_c)/sr_c, 0, 64])
axes[1, 0].set_title('Cat: Continuous Harmonic Bands', fontsize=15, fontweight='bold', color='#0B1E42', pad=8)
axes[1, 0].set_xlabel('Time (seconds)', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[1, 0].set_ylabel('Mel Frequency Bin', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[1, 0].tick_params(axis='both', labelsize=11.5)
axes[1, 0].text(0.04, 0.82, 'Horizontal Harmonics', transform=axes[1, 0].transAxes,
                fontsize=11.5, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#0B1E42', alpha=0.9, lw=1))

axes[1, 1].imshow(mel_d, origin='lower', aspect='auto', cmap='magma', extent=[0, len(sig_d)/sr_d, 0, 64])
axes[1, 1].set_title('Dog: Wideband Transient Burst', fontsize=15, fontweight='bold', color='#0B1E42', pad=8)
axes[1, 1].set_xlabel('Time (seconds)', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[1, 1].set_ylabel('Mel Frequency Bin', fontsize=12.5, fontweight='bold', color='#0B1E42')
axes[1, 1].tick_params(axis='both', labelsize=11.5)
axes[1, 1].text(0.04, 0.82, 'Vertical Impulse + Silence', transform=axes[1, 1].transAxes,
                fontsize=11.5, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#0B1E42', alpha=0.9, lw=1))

plt.tight_layout()
plt.savefig(figures_dir / 'slide6_acoustic_contrast.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide6_acoustic_contrast.png', dpi=300, bbox_inches='tight')
plt.close()
print('Generated slide6_acoustic_contrast.pdf with larger size')


# ==============================================================================
# 3. Slide 13: Model B Training Dynamics (Large Projector-Ready Curves)
# ==============================================================================
with open('cats_dogs_ml_project.ipynb') as f:
    nb = json.load(f)

lines = nb['cells'][24]['outputs'][0]['text']
tr_loss, val_loss, tr_acc, val_bacc = [], [], [], []
for l in lines:
    m = re.search(r'epoch\s+(\d+)\s+\|\s+train loss ([\d\.]+)\s+acc ([\d\.]+)\s+\|\s+val loss ([\d\.]+)\s+win-bacc ([\d\.]+)\s+file-bacc ([\d\.]+)', l)
    if m:
        tr_loss.append(float(m.group(2)))
        tr_acc.append(float(m.group(3)))
        val_loss.append(float(m.group(4)))
        val_bacc.append(float(m.group(6)))

epochs = list(range(1, len(tr_loss) + 1))

fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.0))

axes[0].plot(epochs, tr_loss, label='Train Loss', color='#159E9C', lw=2.8)
axes[0].plot(epochs, val_loss, label='Val Loss', color='#C44745', lw=2.8)
axes[0].axvline(30, color='#0B1E42', linestyle=':', lw=2.0, label='Best Checkpoint (Ep 30)')
axes[0].scatter(30, val_loss[29], color='#0B1E42', s=85, zorder=5)
axes[0].set_title('Cross-Entropy Loss', fontsize=16, fontweight='bold', color='#0B1E42', pad=12)
axes[0].set_xlabel('Epoch', fontsize=13.5, fontweight='bold', color='#0B1E42')
axes[0].set_ylabel('Loss', fontsize=13.5, fontweight='bold', color='#0B1E42')
axes[0].tick_params(axis='both', labelsize=12)
axes[0].grid(alpha=0.35, linestyle='--')
axes[0].legend(loc='upper right', fontsize=11.5, frameon=True)
axes[0].text(30, 0.48, 'Min Val Loss:\n0.214', ha='center', fontsize=11.5, fontweight='bold', color='#0B1E42',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#0B1E42', lw=1.4))

axes[1].plot(epochs, [a * 100 for a in tr_acc], label='Train Window Acc', color='#159E9C', lw=2.8)
axes[1].plot(epochs, [b * 100 for b in val_bacc], label='Val File Balanced Acc', color='#C44745', lw=2.8)
axes[1].axvline(30, color='#0B1E42', linestyle=':', lw=2.0)
axes[1].scatter(30, val_bacc[29] * 100, color='#0B1E42', s=85, zorder=5)
axes[1].set_title('Accuracy Dynamics', fontsize=16, fontweight='bold', color='#0B1E42', pad=12)
axes[1].set_xlabel('Epoch', fontsize=13.5, fontweight='bold', color='#0B1E42')
axes[1].set_ylabel('Accuracy (%)', fontsize=13.5, fontweight='bold', color='#0B1E42')
axes[1].tick_params(axis='both', labelsize=12)
axes[1].grid(alpha=0.35, linestyle='--')
axes[1].legend(loc='lower right', fontsize=11.5, frameon=True)
axes[1].text(30, 68, 'Epoch 30:\n97.1% Val BAcc\n(26/27 files)', ha='center', fontsize=11.5, fontweight='bold', color='#0B1E42',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#0B1E42', lw=1.4))

plt.tight_layout()
plt.savefig(figures_dir / 'slide13_training_curves.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide13_training_curves.png', dpi=300, bbox_inches='tight')
plt.close()
print('Generated slide13_training_curves.pdf')


# ==============================================================================
# 4. Slide 15: Error Analysis Waveforms (Projector-Ready Failure Audit)
# ==============================================================================
sr18, s18 = sci_wav.read(dataset_path / 'dog_barking_18.wav')
if s18.ndim == 2: s18 = s18.mean(axis=1)
s18 = s18.astype(np.float32) / (np.max(np.abs(s18)) + 1e-8)
t18 = np.linspace(0, len(s18)/sr18, len(s18))

sr21, s21 = sci_wav.read(dataset_path / 'dog_barking_21.wav')
if s21.ndim == 2: s21 = s21.mean(axis=1)
s21 = s21.astype(np.float32) / (np.max(np.abs(s21)) + 1e-8)
t21 = np.linspace(0, len(s21)/sr21, len(s21))

fig, axes = plt.subplots(2, 1, figsize=(10.8, 5.2), sharex=False)

axes[0].plot(t18, s18, color='#C44745', lw=1.3)
axes[0].set_title('dog_barking_18.wav (13.01 s) — 2 Brief Barks Diluted by 15 Silent Windows',
                  fontsize=14.5, fontweight='bold', color='#0B1E42', pad=8)
axes[0].set_ylabel('Norm. Amp', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0].tick_params(axis='both', labelsize=11)
axes[0].grid(alpha=0.3, linestyle='--')
axes[0].text(0.98, 0.78, 'Uniform: p_dog = 0.351 (False Cat)\nEnergy: p_dog = 0.448',
             transform=axes[0].transAxes, ha='right', va='top', fontsize=11.5, fontweight='bold', color='#0B1E42',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#FDF2F2', edgecolor='#C44745', lw=1.3))

axes[1].plot(t21, s21, color='#C44745', lw=1.3)
axes[1].set_title('dog_barking_21.wav (8.68 s) — Sharp Bark Diluted by Ambient Silence',
                  fontsize=14.5, fontweight='bold', color='#0B1E42', pad=8)
axes[1].set_xlabel('Time (seconds)', fontsize=12, fontweight='bold', color='#0B1E42')
axes[1].set_ylabel('Norm. Amp', fontsize=12, fontweight='bold', color='#0B1E42')
axes[1].tick_params(axis='both', labelsize=11)
axes[1].grid(alpha=0.3, linestyle='--')
axes[1].text(0.98, 0.78, 'Uniform: p_dog = 0.202 (False Cat)\nEnergy: p_dog = 0.415 (Closer to dog)',
             transform=axes[1].transAxes, ha='right', va='top', fontsize=11.5, fontweight='bold', color='#0B1E42',
             bbox=dict(boxstyle='round,pad=0.35', facecolor='#FDF2F2', edgecolor='#C44745', lw=1.3))

plt.tight_layout()
plt.savefig(figures_dir / 'slide15_error_audit.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide15_error_audit.png', dpi=300, bbox_inches='tight')
plt.close()
print('Generated slide15_error_audit.pdf')

print('All figures regenerated successfully!')
