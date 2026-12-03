# MIC: Motion-Informed Coil selection for speech MRI

MIC picks the receiver channels that "see" the moving articulators (the lips,
tongue, velum and larynx). It ranks every channel by how strongly its k-space
**phase** varies with articulatory motion. It needs no navigator, no trigger
and no anatomical prior, and it runs as a preprocessing step before any
non-Cartesian SENSE reconstruction.

## Why
Head/neck arrays have 20 to 64 channels. Coil compression (PCA, SVD, GCC) and
energy-based selection keep the channels with the most **signal energy**. In
speech MRI, those are mostly the channels over the skull and the brain, which do
not move. Their static signal then dominates the vocal tract and adds spiral
aliasing. MIC keeps the channels with the most **motion** instead.

## How it works
1. **Pre-whiten** the k-space using the noise pre-scan, so that correlated noise does not look like variance.
2. Take the **wrapped phase** of every sample, flatten space x time, and mean-centre each channel.
   The phase is not unwrapped on purpose. Slow field drift spreads evenly over all
   channels, while fast articulatory phase changes survive. In effect, the wrapped
   phase acts as a temporal high-pass filter.
3. **PCA (SVD)** of that matrix. The motion score of channel c is `M_c = sum_j |V_jc|` over the leading components.
4. The highest-scoring channel becomes the reference. Every channel is correlated with it (`r_c`).
5. **Selection:**
   * **top-k mode:** keep the k channels with the highest |r_c|.
   * **automatic mode:** keep the channels above a percentile of M_c whose |r_c| is above the mean.

The extra cost over energy-based compression is negligible: a phase extraction
and an Nc x Nc correlation.

## Results (journal manuscript, under review)
The study scanned four volunteers on a 0.55 T system (20-channel coil) and on a
3 T system (64-channel coil), for 20 scans of real-time spiral speech MRI (reading,
picture description, free speech). MIC was compared with PCA, SVD, GCC,
energy-based selection and coil sketching at 2, 4, 6 and 8 channels.

* MIC had the **highest articulatory selectivity** at every channel count.
  At N = 4 to 6 it was significantly above the energy-based and compression
  baselines (Holm-corrected p < 0.05 to 0.001), and comparable to coil sketching.
* MIC had the **highest motion specificity**, above every baseline including coil sketching, at N = 4 to 6.
* The results were consistent across field strengths, coils and speech tasks, with **no reconstruction overhead**.
* MIC is **deterministic**, whereas coil sketching changes with the random seed.

## Usage
```python
from MIC_Motion_Informed_Coil_Selection import MIC_Coil_Selection

# kspace: pre-whitened, shape (n_coils, n_samples, n_interleaves, n_repetitions)
mic = MIC_Coil_Selection(kspace, top_k=4)          # or top_k=None for automatic selection
result = mic.run()
coils = result["mobile_coils_phase"]               # selected channels (phase PCA, as in the paper)
kspace_reduced = kspace[coils]
```

| Parameter | Default | Meaning |
|---|---|---|
| `top_k` | `None` | number of channels to keep; `None` means automatic selection |
| `percentile_threshold` | 70 | percentile of the motion score used in automatic mode |
| `n_components` | all | number of principal components used for the score |
| `central_fraction` | 1.0 | fraction of central k-space samples to use |
| `exclude_initial_fraction` | 0.2 | fraction of initial repetitions to drop (transient, before steady state) |
| `plot_flag` | `False` | plot the scores and the correlations |

`result` also contains the magnitude-PCA scores (`coil_activity_mag`,
`mobile_coils_mag`) for comparison. The paper uses the phase.

Requirements: `numpy`, `scikit-learn`, `matplotlib`, `seaborn` (`pip install -r requirements.txt`).

## Citation
If you use MIC, please cite the ISMRM 2026 abstract:

> da Mota Alves de Castro N, Leitão D, Maier A, Hutter J, Perez-Toro PA. *MIC: Automatic Motion-Informed Coil Selection For Speech Real-Time MRI.*
> Proceedings of the 2026 ISMRM-ISMRT Annual Meeting & Exhibition, Cape Town, South Africa. Program #468-06-015.

A full journal paper (Alves de Castro, Liu, Hasan, Leitão, Maier, Hutter, Pérez-Toro,
*A motion-informed coil selection framework for speech MRI*) is under review;
its reference will be added here once it is published.

## Licence
MIT. Questions and collaborations: nyvenn.castro@fau.de
