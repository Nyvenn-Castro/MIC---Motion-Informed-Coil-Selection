"""Helpers of MIC, one section per step of the method (numpy only).

Author: Nyvenn Alves de Castro, 2026. Used by MIC.py.
"""
import numpy as np


# ==============================================================================
# Step 1: samples at the k-space centre
# ==============================================================================

def centre_weights(traj, n_samples, n_arms, matrix, r0_dk=2.0):
    """Which samples of every arm lie within r0_dk k-space steps of k = 0.

    Args:
        traj: Trajectory (2, n_samples_traj, n_arms), k-space edge at radius 0.5.
        n_samples: Samples per arm present in the k-space array.
        n_arms: Arms per repetition.
        matrix: Image matrix size (pixels), sets the k-space step 1 / matrix.
        r0_dk: Radius of the centre region, in k-space steps.

    Returns:
        Tuple (w, n_used): 0/1 weights (n_used, n_arms) and the number of
        leading samples per arm that hold every centre sample.
    """
    t = np.asarray(traj, np.float64)[:2, :n_samples, :n_arms]
    rad = np.hypot(t[0], t[1])
    centre = rad < r0_dk / float(matrix)
    # a coarse trajectory can miss the radius: fall back to the 3 nearest samples per arm
    if centre.sum(0).min() < 3:
        centre = np.zeros_like(centre)
        centre[np.argsort(rad, axis=0)[:3], np.arange(n_arms)[None, :]] = True
    n_used = int(np.nonzero(centre.any(1))[0].max()) + 1
    return centre[:n_used].astype(float), n_used


# ==============================================================================
# Step 2: centre signal, one complex value per coil and acquisition
# ==============================================================================

def centre_signal(kspace, w, skip):
    """Mean of the centre samples per coil, repetition and arm.

    Args:
        kspace: (n_coils, n_samples, n_arms, n_reps), at least the leading
            w.shape[0] samples of every arm.
        w: Centre weights from centre_weights.
        skip: Leading repetitions to drop (approach to steady state).

    Returns:
        Complex array (n_coils, n_reps - skip, n_arms).
    """
    nc, _, na, nr = kspace.shape
    m = w.shape[0]
    d = np.empty((nc, nr - skip, na), np.complex128)
    for i, rep in enumerate(range(skip, nr)):
        d[:, i, :] = (kspace[:, :m, :, rep] * w).sum(1) / w.sum(0)
    return d


# ==============================================================================
# Step 3: remove the static part, arm by arm
# ==============================================================================

def detrend_per_arm(d):
    """Remove a linear trend (mean and slow drift) from every arm index separately.

    The arms sample the centre slightly differently, so a fixed per-arm offset
    repeats with the arm order: a line at 1 / (n_arms TR) and its harmonics.
    Removing it per arm leaves only what changes in time.

    Args:
        d: Centre signal (n_coils, n_times, n_arms).

    Returns:
        The detrended signal, same shape (modified in place).
    """
    nc, nt, na = d.shape
    tt = np.linspace(-1.0, 1.0, nt)
    G = np.stack([np.ones_like(tt), tt], 1)
    coef = np.linalg.lstsq(G, d.transpose(1, 0, 2).reshape(nt, -1), rcond=None)[0]
    d -= (G @ coef).reshape(nt, nc, na).transpose(1, 0, 2)
    return d


# ==============================================================================
# Step 4: spectrum in the motion band
# ==============================================================================

def band_spectrum(x, tr_s, band):
    """Spectrum of the centre signal inside a frequency band.

    No window: a Hann window changed nothing in the ranking and made it less
    reproducible between the two halves of a scan (tests of 2026-11-09).

    Args:
        x: Centre signal (n_coils, n_times) in acquisition order.
        tr_s: Time between acquisitions (repetition time), s.
        band: (low, high) in Hz, applied to both signs of the frequency, or
            None for the whole spectrum except 0 Hz.

    Returns:
        Tuple (spectrum, n_bins): complex (n_coils, n_bins), scaled by 1/sqrt(T).

    Raises:
        ValueError: If the band holds fewer than 4 bins per coil.
    """
    nc, T = x.shape
    X = np.fft.fft(x, axis=1)
    f = np.abs(np.fft.fftfreq(T, d=tr_s))
    inb = (f >= band[0]) & (f <= band[1]) if band is not None else f > 0
    # the regression on the other coils needs well more bins than coils
    if inb.sum() < 4 * nc:
        raise ValueError(f"only {inb.sum()} bins in {band} Hz for {nc} coils: "
                         "the scan is too short for the coherence estimate")
    return X[:, inb] / np.sqrt(T), int(inb.sum())


# ==============================================================================
# Step 5: power each coil shares with the rest of the array
# ==============================================================================

def explained_power(spectrum):
    """In-band power of each coil that the other coils explain, out of sample.

    Every coil sees the same motion with its own sensitivity and gain, so its
    spectrum is predicted by a complex weighted sum of the other coils. Noise
    and single-channel artefacts are not, so they are not counted. The weights
    are fitted on the even bins and tested on the odd ones, then the reverse.

    Args:
        spectrum: In-band spectrum (n_coils, n_bins).

    Returns:
        Tuple (explained, total): per-coil explained and total power in the
        held-out folds.
    """
    nc, nb = spectrum.shape
    fold = np.arange(nb) % 2
    expl, total = np.zeros(nc), np.zeros(nc)
    for c in range(nc):
        o = [j for j in range(nc) if j != c]
        # fit on one fold, evaluate on the other: in sample the fit also absorbs private noise
        for k in (0, 1):
            tr_, te = fold == k, fold != k
            wgt = np.linalg.lstsq(spectrum[o][:, tr_].T, spectrum[c, tr_], rcond=None)[0]
            res = spectrum[c, te] - wgt @ spectrum[o][:, te]
            expl[c] += np.sum(np.abs(spectrum[c, te]) ** 2) - np.sum(np.abs(res) ** 2)
            total[c] += np.sum(np.abs(spectrum[c, te]) ** 2)
    return expl, total


# ==============================================================================
# Synthetic example (used by MIC.py when run as a script)
# ==============================================================================

def synthetic_scan(seed=0):
    """A spiral-out scan of a static head with a "tongue" moving at 4 Hz, 12 coils.

    Returns:
        Tuple (kspace, traj, tr_s, matrix, truth): k-space (12, 300, 8, 300),
        trajectory (2, 300, 8), TR, matrix size and each coil's share of
        sensitivity on the tongue.
    """
    rng = np.random.default_rng(seed)
    N, nc, ns, na, nr, tr = 48, 12, 300, 8, 300, 5e-3

    # image grid and Gaussian coil sensitivities around the head
    y, x = (np.mgrid[:N, :N] + 0.5) / N - 0.5
    head = (x ** 2 + y ** 2 < 0.38 ** 2).astype(float)
    tongue = ((x - 0.15) ** 2 + (y + 0.15) ** 2 < 0.06 ** 2).astype(float)
    ang = np.linspace(0, 2 * np.pi, nc, endpoint=False)
    sens = np.stack([np.exp(-((x - 0.45 * np.cos(a)) ** 2 + (y - 0.45 * np.sin(a)) ** 2) / 0.04)
                     for a in ang])

    # spiral-out arms, k in cycles/pixel (edge of k-space at radius 0.5)
    s = np.linspace(0, 1, ns)
    traj = np.stack([np.stack([0.5 * s * np.cos(2 * np.pi * 6 * s + 2 * np.pi * a / na),
                               0.5 * s * np.sin(2 * np.pi * 6 * s + 2 * np.pi * a / na)])
                     for a in range(na)], -1)
    k = traj.transpose(2, 1, 0).reshape(-1, 2)
    E = np.exp(-2j * np.pi * (k[:, 0:1] * (x.ravel() * N) + k[:, 1:2] * (y.ravel() * N)))

    # acquisition order: repetition outer, arm inner, the tongue moves within every repetition
    kspace = np.empty((nc, ns, na, nr), np.complex64)
    for r in range(nr):
        for a in range(na):
            img = head + 0.6 * tongue * np.sin(2 * np.pi * 4.0 * (r * na + a) * tr)
            kspace[:, :, a, r] = (E[a * ns:(a + 1) * ns] @ (sens * img).reshape(nc, -1).T).T
    kspace += (rng.standard_normal(kspace.shape) + 1j * rng.standard_normal(kspace.shape)) * 0.5
    truth = (sens ** 2 * tongue).sum((1, 2)) / (sens ** 2).sum((1, 2))
    return kspace, traj, tr, N, truth
