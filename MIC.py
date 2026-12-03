"""MIC: Motion-Informed Coil selection for dynamic MRI.

Author: Nyvenn Alves de Castro, 2024-2026. Numpy only. Run `python MIC.py` for a
synthetic example.

Input: pre-whitened multi-coil k-space (n_coils, n_samples, n_arms, n_reps),
acquired with the arm index inner (t = rep * n_arms + arm), the same
arm set in every repetition, and every arm starting at the k-space center
(spiral-out, radial or a Cartesian center line). Only the first samples of each
arm are read, so the array may hold just those. The trajectory is
(2, n_samples, n_arms) with the k-space edge of a `matrix`-pixel image at
radius 0.5 (the mri-nufft convention).

Method (one section of helpers.py per step):
  1. Take the samples within `r0_dk` k-space steps of k = 0 on every arm.
  2. Average them: one complex value per coil and acquisition (the
     self-gating signal).
  3. Remove a linear trend from every arm index (the static part).
  4. Keep the spectrum in the motion band (1.5 to 10 Hz for speech, None for
     the whole spectrum).
  5. Score every coil by the in-band power the other coils explain, out of
     sample: how much of the shared motion signal the coil sees.
  6. Keep the n coils with the highest score.


  Code was refactored with Claude Opus 5.5.
"""
import numpy as np

try:
    from . import helpers                    # all helper functions, comes from a bigger codebase
except ImportError:
    import helpers                           # standalone, next to this file for publication purposes

__all__ = ["centre_spectrum", "score", "mic"]


# ==============================================================================
# Steps 1 to 4: spectrum of the k-space centre signal
# ==============================================================================

def centre_spectrum(kspace, traj, tr_s, matrix, band=(1.5, 10.0), r0_dk=2.0, skip_frac=0.1):
    """Motion-band spectrum of the k-space centre signal.

    This is where the magic happens. :)

    Args:
        kspace: Whitened k-space (n_coils, n_samples, n_arms, n_reps).
        traj: Trajectory (2, n_samples, n_arms), k-space edge at radius 0.5.
        tr_s: Repetition time (time between consecutive arms), s.
        matrix: Image matrix size, sets the k-space step.
        band: Motion band (low, high) in Hz, or None for the whole spectrum.
        r0_dk: Radius of the k-space centre region, in k-space steps.
        skip_frac: Fraction of leading repetitions dropped (steady state).

    Returns:
        Tuple (spectrum, info): complex (n_coils, n_bins) and a dict with the
        band, the centre samples per arm, the samples read, the time points
        and the bins.

    Raises:
        ValueError: If the arrays disagree or the scan is too short for the band.
    """
    nc, ns, na, nr = kspace.shape
    if np.shape(traj)[2] != na:
        raise ValueError(f"trajectory has {np.shape(traj)[2]} arms, k-space {na}")
    w, n_used = helpers.centre_weights(traj, ns, na, matrix, r0_dk)
    d = helpers.centre_signal(kspace, w, int(skip_frac * nr))
    d = helpers.detrend_per_arm(d)

    # time axis: repetition outer, arm inner, the acquisition order
    x = d.reshape(nc, -1)
    spectrum, n_bins = helpers.band_spectrum(x, tr_s, band)
    info = {"band_hz": band, "centre_samples_per_arm": int(w.sum(0).min()),
            "samples_read": n_used, "time_points": x.shape[1], "bins": n_bins}
    return spectrum, info


# ==============================================================================
# Step 5: score
# ==============================================================================

def score(spectrum):
    """Coherent power: the in-band power of each coil the other coils explain.

    The data are whitened, so the powers are comparable across coils.

    Args:
        spectrum: Motion-band spectrum (n_coils, n_bins) from centre_spectrum.

    Returns:
        Score per coil (n_coils,), higher = sees more of the shared motion.
    """
    return helpers.explained_power(spectrum)[0]


# ==============================================================================
# Step 6: selection
# ==============================================================================

def mic(kspace, traj, tr_s, matrix, n, **kwargs):
    """Keep the n physical coils that see the most shared motion.

    Args:
        kspace: Whitened k-space (n_coils, n_samples, n_arms, n_reps).
        traj: Trajectory (2, n_samples, n_arms), k-space edge at radius 0.5.
        tr_s: Repetition time, s.
        matrix: Image matrix size.
        n: Number of coils to keep.
        **kwargs: band, r0_dk, skip_frac, passed to centre_spectrum.

    Returns:
        Tuple (reduced, info): the k-space of the kept coils and a dict with
        "kept" (best first), "score" (every coil) and the spectrum info.
    """
    spectrum, info = centre_spectrum(kspace, traj, tr_s, matrix, **kwargs)
    s = score(spectrum)
    kept = np.argsort(s)[::-1][:n]
    info.update(kept=kept.tolist(), score=s.tolist())
    return np.ascontiguousarray(kspace[kept]), info


# ==============================================================================
# Example for MRM submission
# ==============================================================================

if __name__ == "__main__":
    kspace, traj, tr, matrix, truth = helpers.synthetic_scan()
    print("coils by share of sensitivity on the tongue:", np.argsort(truth)[::-1][:7].tolist())
    _, info = mic(kspace, traj, tr, matrix, n=7)
    print("MIC keeps                                   :", info["kept"])

    # a spurious channel (R1.3): the coil that sees the tongue least gets RF spikes
    bad = int(np.argmin(truth))
    hit = np.random.default_rng(1).random(kspace.shape[2:]) < 0.01
    kspace[bad] += (20 * np.abs(kspace[bad, :3]).mean() * hit)[None]
    _, info = mic(kspace, traj, tr, matrix, n=4)
    rank = int(np.argsort(info["score"])[::-1].tolist().index(bad)) + 1
    print(f"with RF spikes on coil {bad}, MIC keeps           : {info['kept']} "
          f"(coil {bad} ranked {rank} of {kspace.shape[0]})")
