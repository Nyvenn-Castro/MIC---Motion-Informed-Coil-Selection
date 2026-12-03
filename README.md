# MIC: Motion-Informed Coil selection

MIC finds the receive channels that see the moving anatomy in real-time MRI
(the articulators in speech MRI) using only the multi-coil k-space, and keeps
those physical channels. It needs no ROI, no navigator, no trigger and no
image reconstruction, so it runs as a pre-processing step before any
reconstruction.

This is the version after the review of the journal manuscript. The version
cited by the submitted manuscript and the ISMRM 2026 abstract is kept unchanged
in [`old_version/`](old_version/), so the changes can be compared line by line.

## Files

| File | What it is |
|---|---|
| `MIC.py` | the method (`mic`, `centre_spectrum`, `score`), and a synthetic example when run as a script |
| `helpers.py` | one section per step of the method |
| `old_version/` | MIC v1, as submitted |

## Usage

```python
import numpy as np
from MIC import mic

# pre-whitening with the noise scan: noise (n_coils, n_noise_samples)
L = np.linalg.cholesky(np.cov(noise))
kspace = np.linalg.solve(L, kspace.reshape(len(L), -1)).reshape(kspace.shape)

# kspace: pre-whitened, (n_coils, n_samples, n_arms, n_reps), repetition outer, arm inner
# traj:   (2, n_samples, n_arms), k-space edge of a `matrix`-pixel image at radius 0.5
reduced, info = mic(kspace, traj, tr_s=5.52e-3, matrix=227, n=4)
print(info["kept"])          # physical channels kept, best first
```

```bash
python MIC.py                # synthetic scan, with and without a channel with RF spikes
```

Requirements: numpy.

## How it works

1. **k-space centre.** Every arm passes through k = 0 (spiral-out, radial, or a
   Cartesian centre line). The samples within 2 k-space steps of the centre are
   averaged per acquisition: one complex value per coil per TR, the coil-weighted
   integral of the image.
2. **Static part removed.** A linear trend is removed from every arm index, so
   the pattern that repeats with the arm order (1 / (n_arms TR) and harmonics)
   and slow drift go away.
3. **Motion band.** The spectrum between 1.5 and 10 Hz (articulation) is
   kept. For another application, set `band` to the motion of
   interest, or `None` for the whole spectrum.
4. **Coherent power.** Every coil sees the same motion with its own sensitivity
   and gain, so its spectrum can be predicted from the other coils. The score is
   the in-band power the other coils explain, fitted on the even frequency bins
   and evaluated on the odd ones, and the reverse. Noise and single-channel artefacts (RF spikes, phase or gain
   instability, drift, an interference tone) are not shared, so they do not count.
5. **Selection.** The n coils with the highest score are kept.

## What changed from v1, and why

| v1 | Problem | Now |
|---|---|---|
| PCA on the wrapped phase of every k-space sample | Away from the centre the whitened signal is at the noise level, so its phase is close to uniform and its variance is the same for every coil. The rows also mix variance across k-space (encoding) with variance in time. | The complex signal at the k-space centre only, analysed as a time series |
| Score = sum of the absolute PCA loadings over all components | With all components the loadings are orthogonal and every column has unit norm, so the score measures how spread a coil is over the components, not how much it moves | Score = power in the motion band that the rest of the array also sees |
| Top-k by correlation with the top coil | The correlation of orthogonal loadings depends on the arbitrary sign of each component | No reference coil and no correlation step |
| No frequency information | Drift, breathing and noise all counted as motion | Per-arm detrend and an explicit motion band |
| No protection against a spurious channel | A channel with a large private artefact could win | Out-of-sample coherence: a private artefact cannot be predicted from the other coils |

## Citation

> da Mota Alves de Castro N, Leitão D, Maier A, Hutter J, Perez-Toro PA. *MIC: Automatic Motion-Informed Coil Selection For Speech Real-Time MRI.*
> Proceedings of the 2026 ISMRM-ISMRT Annual Meeting & Exhibition, Cape Town, South Africa. Program #468-06-015.

The journal paper is under revision. Its reference will be added here once it is published.

## Licence

MIT. Questions and collaborations: nyvenn.castro@fau.de
