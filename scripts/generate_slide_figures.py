import os, glob
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io.wavfile as sci_wav
import matplotlib.pyplot as plt

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent if script_dir.name == 'scripts' else script_dir
figures_dir = project_root / 'figures'
figures_dir.mkdir(parents=True, exist_ok=True)

base_dir = Path(os.path.expanduser('~/.cache/kagglehub/datasets/mmoreaux/audio-cats-and-dogs/versions/5'))
df = pd.read_csv(base_dir / 'train_test_split.csv')
dataset_path = base_dir / 'cats_dogs'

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

# Slide 5 figure
plt.rcParams['font.sans-serif'] = 'Helvetica'
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), gridspec_kw={'width_ratios': [1.1, 1]})

cat_durs = eda_df[eda_df['label'] == 'Cat']['duration'].values
dog_durs = eda_df[eda_df['label'] == 'Dog']['duration'].values

# Boxplot
bp = axes[0].boxplot([cat_durs, dog_durs], tick_labels=['Cat (N=164)', 'Dog (N=113)'],
                     patch_artist=True, widths=0.45,
                     medianprops=dict(color='#0B1E42', lw=2.2),
                     boxprops=dict(lw=1.5), whiskerprops=dict(lw=1.5), capprops=dict(lw=1.5))
bp['boxes'][0].set_facecolor('#159E9C')
bp['boxes'][0].set_alpha(0.65)
bp['boxes'][1].set_facecolor('#C44745')
bp['boxes'][1].set_alpha(0.65)

# Mean markers
axes[0].scatter([1, 2], [cat_durs.mean(), dog_durs.mean()], marker='D', color='#0B1E42', s=55, zorder=5, label='Mean')
axes[0].set_title('Clip Duration Distributions', fontsize=14, fontweight='bold', color='#0B1E42', pad=10)
axes[0].set_ylabel('Duration (seconds)', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0].grid(axis='y', alpha=0.3, linestyle='--')
axes[0].legend(loc='upper right', frameon=True, fontsize=10)
axes[0].text(1, 15.5, f'Median: 10.7s\nIQR: 9.5s', ha='center', fontsize=10, fontweight='semibold', color='#0B1E42')
axes[0].text(2, 14.0, f'Median: 3.9s\nIQR: 4.2s', ha='center', fontsize=10, fontweight='semibold', color='#0B1E42')
axes[0].set_ylim(0, 18.5)

# Total training duration bar chart
cat_train_dur = eda_df[(eda_df['label'] == 'Cat') & (eda_df['split'] == 'Train')]['duration'].sum()
dog_train_dur = eda_df[(eda_df['label'] == 'Dog') & (eda_df['split'] == 'Train')]['duration'].sum()

bars = axes[1].bar(['Cat (Train)', 'Dog (Train)'], [cat_train_dur, dog_train_dur],
                   color=['#159E9C', '#C44745'], alpha=0.75, width=0.45, edgecolor='#0B1E42', lw=1.5)
axes[1].set_title('Total Training Audio Duration', fontsize=14, fontweight='bold', color='#0B1E42', pad=10)
axes[1].set_ylabel('Total Duration (seconds)', fontsize=12, fontweight='bold', color='#0B1E42')
axes[1].grid(axis='y', alpha=0.3, linestyle='--')
axes[1].set_ylim(0, 1150)

for bar, dur, n in zip(bars, [cat_train_dur, dog_train_dur], [115, 64]):
    axes[1].text(bar.get_x() + bar.get_width()/2, dur + 30, f'{dur:.1f} s\n({n} files)',
                 ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0B1E42')

axes[1].text(0.5, 0.75, 'Imbalance Ratio:\n~ 3.0 : 1', transform=axes[1].transAxes,
             ha='center', va='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F4F6F8', edgecolor='#159E9C', lw=1.5))

plt.tight_layout()
plt.savefig(figures_dir / 'slide5_duration_imbalance.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide5_duration_imbalance.png', dpi=300, bbox_inches='tight')
plt.close()

# Slide 6 figure: 1 Cat (cat_54.wav) vs 1 Dog (dog_barking_97.wav)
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
    stft_mag = np.array(frames).T
    mel_spec = np.dot(fb_np, stft_mag)
    return np.log(np.maximum(mel_spec, 1e-5))

fig, axes = plt.subplots(2, 2, figsize=(10.5, 4.4), gridspec_kw={'height_ratios': [1, 1.3], 'width_ratios': [1, 1]})

# Cat sample (cat_54.wav)
sr_c, sig_c = sci_wav.read(dataset_path / 'cat_54.wav')
sig_c = sig_c.astype(np.float32) / (np.max(np.abs(sig_c)) + 1e-7)
t_c = np.arange(len(sig_c)) / sr_c
lmel_c = compute_logmel(sig_c)

# Dog sample (dog_barking_97.wav)
sr_d, sig_d = sci_wav.read(dataset_path / 'dog_barking_97.wav')
sig_d = sig_d.astype(np.float32) / (np.max(np.abs(sig_d)) + 1e-7)
t_d = np.arange(len(sig_d)) / sr_d
lmel_d = compute_logmel(sig_d)

# Cat Waveform
axes[0, 0].plot(t_c, sig_c, color='#159E9C', lw=1.0)
axes[0, 0].set_title('Cat Vocalization (cat_54.wav) — Sustained Meow', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0, 0].set_ylabel('Amplitude', fontsize=10, fontweight='bold', color='#0B1E42')
axes[0, 0].set_xlim(0, t_c[-1])
axes[0, 0].grid(alpha=0.25)

# Dog Waveform
axes[0, 1].plot(t_d, sig_d, color='#C44745', lw=1.0)
axes[0, 1].set_title('Dog Vocalization (dog_97.wav) — Impulsive Bark', fontsize=12, fontweight='bold', color='#0B1E42')
axes[0, 1].set_ylabel('Amplitude', fontsize=10, fontweight='bold', color='#0B1E42')
axes[0, 1].set_xlim(0, t_d[-1])
axes[0, 1].grid(alpha=0.25)

# Cat Log-Mel
im_c = axes[1, 0].imshow(lmel_c, aspect='auto', origin='lower', cmap='magma', extent=[0, t_c[-1], 0, 64])
axes[1, 0].set_xlabel('Time (seconds)', fontsize=10, fontweight='bold', color='#0B1E42')
axes[1, 0].set_ylabel('Mel Bin (0–64)', fontsize=10, fontweight='bold', color='#0B1E42')
axes[1, 0].text(0.04, 0.82, 'Horizontal Harmonics', transform=axes[1, 0].transAxes,
                fontsize=9.5, fontweight='bold', color='white', bbox=dict(boxstyle='round,pad=0.25', facecolor='#0B1E42', alpha=0.85))

# Dog Log-Mel
im_d = axes[1, 1].imshow(lmel_d, aspect='auto', origin='lower', cmap='magma', extent=[0, t_d[-1], 0, 64])
axes[1, 1].set_xlabel('Time (seconds)', fontsize=10, fontweight='bold', color='#0B1E42')
axes[1, 1].set_ylabel('Mel Bin (0–64)', fontsize=10, fontweight='bold', color='#0B1E42')
axes[1, 1].text(0.04, 0.82, 'Vertical Impulse + Silence', transform=axes[1, 1].transAxes,
                fontsize=9.5, fontweight='bold', color='white', bbox=dict(boxstyle='round,pad=0.25', facecolor='#0B1E42', alpha=0.85))

plt.tight_layout()
plt.savefig(figures_dir / 'slide6_acoustic_contrast.pdf', bbox_inches='tight')
plt.savefig(figures_dir / 'slide6_acoustic_contrast.png', dpi=300, bbox_inches='tight')
plt.close()

print('Both figures generated successfully!')
