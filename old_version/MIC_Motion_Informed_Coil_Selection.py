##########################################################################################################################
##########################################################################################################################
# Author: Nyvenn
# Date: 2025/2026
# Description: MIC coil motion PCA classification script for motion informed coil selection pre-processing step..
# Developed and tested for my custom made FLASH SPIRAL sequence and open-source datasets. Used for my PhD Thesis. 
# Later to be implemented in real time.
# If you have found or been handed this script, contact the author before using it. :) 

# MIT License applies to this script.

##########################################################################################################################
##########################################################################################################################

#some useful imports. And essential :)
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

class MIC_Coil_Selection:
    """
    Estimates coils with the highest motion contribution using PCA on magnitude
    and phase of k-space data, and classifies them as mobile or static.

    The initial fraction of the scan is excluded to discard unstable or
    artificially bright frames at the beginning of the acquisition.

    Attributes:
        kspace (np.ndarray): Input k-space array of shape (nCoils, nSamples, nSpirals, nReps).
        n_components (int or None): Number of PCA components. Defaults to nCoils if None.
        central_fraction (float): Fraction of central k-space samples to use (0–1). Default is 1.0.
        percentile_threshold (float): Percentile cutoff for classifying mobile coils. Default is 70.
        exclude_initial_fraction (float): Fraction of initial repetitions to discard (0–1). Default is 0.2.
        coil_activity_mag (np.ndarray or None): Per-coil activity score from magnitude PCA. Populated after run().
        coil_activity_phase (np.ndarray or None): Per-coil activity score from phase PCA. Populated after run().
        mobile_coils_mag (np.ndarray or None): Indices of mobile coils detected via magnitude PCA. Populated after run().
        mobile_coils_phase (np.ndarray or None): Indices of mobile coils detected via phase PCA. Populated after run().

    Example:
        >>> selector = MIC_Coil_Selection(kspace, percentile_threshold=75)
        >>> results = selector.run()
        >>> print(results['mobile_coils_mag'])
        >>> print(selector.mobile_coils_phase)  # also accessible as instance attribute
    """

    def __init__(self, kspace, n_components=None, central_fraction=1.0, percentile_threshold=70, exclude_initial_fraction=0.2, top_k=None, plot_flag=False):
        """
        Initialises the MIC_Coil_Selection instance.

        Args:
            kspace (np.ndarray): K-space data of shape (nCoils, nSamples, nSpirals, nReps).
            n_components (int, optional): Number of PCA components to retain. Defaults to nCoils.
            central_fraction (float, optional): Fraction of central k-space to use for analysis. Defaults to 1.0.
            percentile_threshold (float, optional): Percentile above which a coil is classified as mobile. Defaults to 70.
            exclude_initial_fraction (float, optional): Fraction of initial repetitions to exclude. Defaults to 0.2.
        """
        self.kspace = kspace
        self.n_components = n_components
        self.central_fraction = central_fraction
        self.percentile_threshold = percentile_threshold
        self.exclude_initial_fraction = exclude_initial_fraction
        self.top_k = top_k

        # Outputs (populated after run())
        self.coil_activity_mag = None
        self.coil_activity_phase = None
        self.mobile_coils_mag = None
        self.mobile_coils_phase = None
        
        #Flags for plotting
        self.plot_correlations = plot_flag

    def _exclude_initial_reps(self, kspace):
        """
        Removes the initial fraction of repetitions from the k-space array.

        This step discards early frames that may be unstable or artificially
        bright due to magnetisation settling effects.

        Args:
            kspace (np.ndarray): K-space array of shape (nCoils, nSamples, nSpirals, nReps).

        Returns:
            np.ndarray: Trimmed k-space array with the initial repetitions removed.
        """
        nReps = kspace.shape[-1]
        start_rep = int(nReps * self.exclude_initial_fraction)
        print(
            f"Excluding the first {self.exclude_initial_fraction*100:.1f}% of repetitions "
            f"({start_rep} of {nReps}). Using {nReps - start_rep} remaining reps."
        )
        return kspace[:, :, :, start_rep:]

    def _select_central_kspace(self, kspace):
        """
        Crops the k-space data to the central fraction of samples along the readout dimension.

        Focusing on the k-space centre improves SNR and emphasises low-frequency
        signal variations associated with motion.

        Args:
            kspace (np.ndarray): K-space array of shape (nCoils, nSamples, nSpirals, nReps).

        Returns:
            np.ndarray: Cropped k-space array containing only the central samples.
        """
        nSamples = kspace.shape[1]
        s_start = int(nSamples * (1 - self.central_fraction) / 2)
        s_end   = int(nSamples - nSamples * (1 - self.central_fraction) / 2)
        return kspace[:, s_start:s_end, :, :]

    def _flatten(self, kspace_central):
        """
        Flattens the k-space data into 2D observation matrices for PCA.

        Each coil becomes a feature and each k-space point becomes an observation,
        producing matrices of shape (nObs, nCoils) for both magnitude and phase.

        Args:
            kspace_central (np.ndarray): Cropped k-space array of shape (nCoils, nSamples, nSpirals, nReps).

        Returns:
            tuple[np.ndarray, np.ndarray]:
                - data_mag (np.ndarray): Magnitude data of shape (nObs, nCoils).
                - data_phase (np.ndarray): Phase data of shape (nObs, nCoils).
        """
        nCoils = kspace_central.shape[0]
        nObs = kspace_central.shape[1] * kspace_central.shape[2] * kspace_central.shape[3]
        data_mag   = np.abs(kspace_central).reshape(nCoils, nObs).T
        data_phase = np.angle(kspace_central).reshape(nCoils, nObs).T
        return data_mag, data_phase

    def _run_pca(self, data):
        """
        Fits a PCA model and computes per-coil activity scores and raw loadings.

        The activity score is the sum of absolute loadings across all components.
        Raw loadings are stored so that cross-coil correlation can be computed
        during classification when no percentile threshold is provided.

        Args:
            data (np.ndarray): Observation matrix of shape (nObs, nCoils).

        Returns:
            tuple[np.ndarray, np.ndarray]:
                - activity (np.ndarray): Per-coil activity scores of shape (nCoils,).
                - loadings (np.ndarray): PCA loadings of shape (n_components, nCoils).
        """
        pca = PCA(n_components=self.n_components)
        pca.fit(data)
        loadings = pca.components_                      # (n_components, nCoils)
        activity = np.sum(np.abs(loadings), axis=0)     # (nCoils,)
        return activity, loadings

    def _plot_correlations(self, loadings, reference_idx, correlations, label=""):
        """
        Plots the correlation matrix of PCA loading vectors across all coils,
        and highlights the per-coil correlation with the reference coil.
        Publication-ready figures using Seaborn.

        Args:
            loadings (np.ndarray): PCA loadings of shape (n_components, nCoils).
            reference_idx (int): Index of the reference (highest-activity) coil.
            correlations (np.ndarray): Absolute correlations with the reference coil, shape (nCoils,).
            label (str): Optional label to identify magnitude or phase in the plot title.
        """

        nCoils      = loadings.shape[1]
        corr_matrix = np.abs(np.corrcoef(loadings.T))   # (nCoils, nCoils)
        np.fill_diagonal(corr_matrix, np.nan)            # diagonal → white

        threshold = np.mean(correlations)

        # --- Colour scheme ---
        # Heatmap: blue (low) → green (high), white for diagonal (NaN)
        cmap_corr = LinearSegmentedColormap.from_list(
            "blue_green", ["#2166ac", "#4dac26"], N=256
        )
        cmap_corr.set_bad(color="white")

        # Bar colours
        bar_colors = [
            "#2ecc71" if i == reference_idx          # green  — reference
            else "#2166ac" if correlations[i] >= threshold   # blue   — mobile
            else "#b0b0b0"                                    # grey   — static
            for i in range(nCoils)
        ]

        sns.set_theme(style="ticks", context="paper", font_scale=1.2)
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # -----------------------------------------------------------------------
        # Left — correlation heatmap
        # -----------------------------------------------------------------------
        sns.heatmap(
            corr_matrix,
            ax          = axes[0],
            cmap        = cmap_corr,
            vmin        = 0,
            vmax        = 1,
            square      = True,
            linewidths  = 0,
            cbar_kws    = {"label": "|Pearson r|", "shrink": 0.8},
            mask        = np.zeros_like(corr_matrix, dtype=bool),  # show all cells
        )

        # Highlight reference coil row/column
        axes[0].add_patch(plt.Rectangle(
            (reference_idx, 0), 1, nCoils,
            fill=False, edgecolor="#2ecc71", linewidth=2, clip_on=False
        ))
        axes[0].add_patch(plt.Rectangle(
            (0, reference_idx), nCoils, 1,
            fill=False, edgecolor="#2ecc71", linewidth=2, clip_on=False
        ))

        axes[0].set_title(f"Loading correlation matrix [{label}]", fontweight="bold", pad=10)
        axes[0].set_xlabel("Coil index")
        axes[0].set_ylabel("Coil index")
        axes[0].tick_params(axis="both", labelsize=9)

        # -----------------------------------------------------------------------
        # Right — bar chart
        # -----------------------------------------------------------------------
        coils = np.arange(nCoils)
        axes[1].bar(coils, correlations, color=bar_colors, width=0.7, edgecolor="white", linewidth=0.4)
        axes[1].axhline(
            threshold, color="black", linestyle="--", linewidth=1.2,
            label=f"Mean threshold ({threshold:.2f})"
        )

        # Legend proxies
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#2ecc71", label=f"Reference coil ({reference_idx})"),
            Patch(facecolor="#2166ac", label="Mobile coil"),
            Patch(facecolor="#b0b0b0", label="Static coil"),
        ]
        axes[1].legend(handles=legend_elements, frameon=False, fontsize=9)

        axes[1].set_xlabel("Coil index")
        axes[1].set_ylabel("|Pearson r| with reference coil")
        axes[1].set_title("Correlation with highest-scoring coil", fontweight="bold", pad=10, fontsize=14)
        axes[1].set_xlim(-0.5, nCoils - 0.5)
        axes[1].set_xticks(coils)
        axes[1].set_xticklabels([f"C{i}" for i in coils], rotation=0, fontsize=8, fontweight="bold")
        axes[1].set_ylim(0, 1.05)
        axes[1].tick_params(axis="both", labelsize=9)
        sns.despine(ax=axes[1])

        plt.tight_layout()
        plt.show()

    def _classify(self, activity, loadings, label=""):
        """
        Classifies coils as mobile using one of three strategies, evaluated in priority order:

        1. top_k (highest priority): selects the k coils with the highest activity scores directly,
        regardless of correlation or threshold.
        2. percentile_threshold: selects coils whose activity score meets or exceeds the given percentile.
        3. Auto correlation (fallback): uses the highest-activity coil as a reference and selects
        coils whose loading vector correlates above the mean correlation with the reference.

        Args:
            activity (np.ndarray): Per-coil activity scores of shape (nCoils,).
            loadings (np.ndarray): PCA loadings of shape (n_components, nCoils).
            label (str): Optional label passed to correlation plots (e.g. 'Magnitude', 'Phase').

        Returns:
            tuple[np.ndarray, float]:
                - mobile_coils (np.ndarray): Indices of coils classified as mobile.
                - threshold (float): Threshold used (activity cutoff, percentile value, or mean correlation).
        """
        if self.top_k is not None:
            reference_idx    = np.argmax(activity)
            reference_vector = loadings[:, reference_idx]

            correlations = np.array([
                np.abs(np.corrcoef(reference_vector, loadings[:, c])[0, 1])
                for c in range(loadings.shape[1])
            ])

            ranked       = np.argsort(correlations)[::-1]        # descending correlation
            mobile_coils = ranked[:self.top_k]                   # top-k most correlated — keep rank order
            threshold    = correlations[ranked[self.top_k - 1]]  # correlation of last selected coil

            print(f"Top-k mode [{label}]: reference coil = {reference_idx}, "
                f"selecting {self.top_k} most correlated coils → {mobile_coils}, "
                f"minimum correlation = {threshold:.3f}")
            
            if self.plot_correlations:
                self._plot_correlations(loadings, reference_idx, correlations, label=label)

        elif self.percentile_threshold is not None:
            threshold    = np.percentile(activity, self.percentile_threshold)
            mobile_coils = np.where(activity >= threshold)[0]

        else:
            print("Running auto mode...")
            reference_idx    = np.argmax(activity)
            reference_vector = loadings[:, reference_idx]

            correlations = np.array([
                np.abs(np.corrcoef(reference_vector, loadings[:, c])[0, 1])
                for c in range(loadings.shape[1])
            ])

            # Excluir o coil de referência (correlação = 1.0) do cálculo do threshold
            mask = np.ones(len(correlations), dtype=bool)
            mask[reference_idx] = False
            threshold = np.mean(correlations[mask])

            mobile_coils = np.where(correlations >= threshold)[0]

            print(f"Auto mode [{label}]: reference coil = {reference_idx}, "
                f"correlation threshold = {threshold:.3f}")

            if self.plot_correlations:
                self._plot_correlations(loadings, reference_idx, correlations, label=label)

        return mobile_coils, threshold


    def _plot(self, coil_activity_mag, coil_activity_phase, threshold_mag, threshold_phase):
        """
        Produces a grouped bar chart comparing magnitude and phase PCA activity scores per coil.

        Threshold lines for each modality are overlaid to visualise the mobile/static boundary.

        Args:
            coil_activity_mag (np.ndarray): Per-coil activity scores from magnitude PCA.
            coil_activity_phase (np.ndarray): Per-coil activity scores from phase PCA.
            threshold_mag (float): Classification threshold for magnitude activity.
            threshold_phase (float): Classification threshold for phase activity.
        """
        nCoils = len(coil_activity_mag)
        coils = np.arange(nCoils)
        plt.figure(figsize=(10, 5))
        plt.bar(coils - 0.2, coil_activity_mag,  width=0.4, label="Magnitude PCA")
        plt.bar(coils + 0.2, coil_activity_phase, width=0.4, label="Phase PCA")
        plt.axhline(threshold_mag,   color='blue',   linestyle='--', alpha=0.5, label='Mag threshold')
        plt.axhline(threshold_phase, color='orange',  linestyle='--', alpha=0.5, label='Phase threshold')
        plt.xlabel("Coil")
        plt.ylabel("Activity / Motion estimate")
        plt.title("Motion coil estimate")
        plt.legend()
        plt.show()

    def run(self):
        """
        Executes the full coil motion-detection pipeline.

        Steps:
            1. Exclude the initial fraction of repetitions.
            2. Crop to the central k-space region.
            3. Flatten magnitude and phase into observation matrices.
            4. Fit PCA and compute per-coil activity scores.
            5. Classify coils as mobile or static via percentile thresholding.
            6. Plot comparative bar charts and print results.

        Returns:
            dict: A dictionary containing:
                - ``coil_activity_mag`` (np.ndarray): Per-coil activity scores from magnitude PCA.
                - ``coil_activity_phase`` (np.ndarray): Per-coil activity scores from phase PCA.
                - ``mobile_coils_mag`` (np.ndarray): Indices of mobile coils (magnitude PCA).
                - ``mobile_coils_phase`` (np.ndarray): Indices of mobile coils (phase PCA).
        """
        nCoils = self.kspace.shape[0]
        if self.n_components is None:
            self.n_components = nCoils

        kspace = self._exclude_initial_reps(self.kspace)
        kspace = self._select_central_kspace(kspace)

        data_mag, data_phase = self._flatten(kspace)

        self.coil_activity_mag,   loadings_mag   = self._run_pca(data_mag)
        self.coil_activity_phase, loadings_phase = self._run_pca(data_phase)

        self.mobile_coils_mag,   threshold_mag   = self._classify(self.coil_activity_mag,   loadings_mag)
        self.mobile_coils_phase, threshold_phase = self._classify(self.coil_activity_phase, loadings_phase)
        
        if self.plot_correlations:
            self._plot(self.coil_activity_mag, self.coil_activity_phase, threshold_mag, threshold_phase)

        print("Mobile coils (magnitude PCA):", self.mobile_coils_mag)
        print("Mobile coils (phase PCA):",     self.mobile_coils_phase)

        return {
            'coil_activity_mag':   self.coil_activity_mag,
            'coil_activity_phase': self.coil_activity_phase,
            'mobile_coils_mag':    self.mobile_coils_mag,
            'mobile_coils_phase':  self.mobile_coils_phase,
        }
        

##########################################################################################################################
##########################################################################################################################
# Saving the previous version submited to ISMRM 2026. 
##########################################################################################################################
##########################################################################################################################

# def MIC_Coil_selection(kspace, n_components=None, central_fraction=1.0, percentile_threshold=70, exclude_initial_fraction=0.2):
#     """
#     Estima coils com maior motion via PCA sobre magnitude e fase, e classifica como móveis ou estáticos.
#     Exclui a fração inicial do scan (para remover frames muito brilhantes ou instáveis).

#     Args:
#         kspace: array (nCoils, nSamples, nSpirals, nReps)
#         n_components: número de componentes PCA (default = nCoils)
#         central_fraction: fração do k-space central a usar (0-1)
#         percentile_threshold: percentil para classificar coils móveis
#         exclude_initial_fraction: fração inicial (0–1) das repetições a excluir (default = 0.2)
        
#     Returns:
#         dict com:
#             coil_activity_mag
#             coil_activity_phase
#             mobile_coils_mag
#             mobile_coils_phase
#     """
#     nCoils, nSamples, nSpirals, nReps = kspace.shape
#     if n_components is None:
#         n_components = nCoils

#     # --- Excluir fração inicial ---
#     start_rep = int(nReps * exclude_initial_fraction)
#     kspace = kspace[:, :, :, start_rep:]
#     nReps_used = kspace.shape[-1]
#     print(f"Excluindo as primeiras {exclude_initial_fraction*100:.1f}% das repetições ({start_rep} de {nReps}). Usando {nReps_used} reps restantes.")

#     # --- Seleciona região central do k-space ---
#     s_start = int(nSamples*(1-central_fraction)/2)
#     s_end   = int(nSamples - nSamples*(1-central_fraction)/2)
#     kspace_central = kspace[:, s_start:s_end, :, :]
    
#     # --- Flatten: cada coil = feature, cada ponto = observação ---
#     nObs = kspace_central.shape[1]*kspace_central.shape[2]*kspace_central.shape[3]
#     data_mag = np.abs(kspace_central).reshape(nCoils, nObs).T
#     data_phase = np.angle(kspace_central).reshape(nCoils, nObs).T
    
#     # --- PCA magnitude ---
#     pca_mag = PCA(n_components=n_components)
#     pca_mag.fit(data_mag)
#     loadings_mag = pca_mag.components_
#     coil_activity_mag = np.sum(np.abs(loadings_mag), axis=0)
    
#     # --- PCA phase ---
#     pca_phase = PCA(n_components=n_components)
#     pca_phase.fit(data_phase)
#     loadings_phase = pca_phase.components_
#     coil_activity_phase = np.sum(np.abs(loadings_phase), axis=0)
    
#     # --- Classificação automática ---
#     threshold_mag = np.percentile(coil_activity_mag, percentile_threshold)
#     threshold_phase = np.percentile(coil_activity_phase, percentile_threshold)
    
#     mobile_coils_mag = np.where(coil_activity_mag >= threshold_mag)[0]
#     mobile_coils_phase = np.where(coil_activity_phase >= threshold_phase)[0]
    
#     # --- Plots comparativos ---
#     coils = np.arange(nCoils)
#     plt.figure(figsize=(10,5))
#     plt.bar(coils-0.2, coil_activity_mag, width=0.4, label="Magnitude PCA")
#     plt.bar(coils+0.2, coil_activity_phase, width=0.4, label="Phase PCA")
#     plt.axhline(threshold_mag, color='blue', linestyle='--', alpha=0.5, label='Mag threshold')
#     plt.axhline(threshold_phase, color='orange', linestyle='--', alpha=0.5, label='Phase threshold')
#     plt.xlabel("Coil")
#     plt.ylabel("Activity / Motion estimate")
#     plt.title(f"Motion coil estimate")
#     plt.legend()
#     plt.show()
    
#     print("Coils móveis (magnitude PCA):", mobile_coils_mag)
#     print("Coils móveis (phase PCA):", mobile_coils_phase)
    
#     return {
#         'coil_activity_mag': coil_activity_mag,
#         'coil_activity_phase': coil_activity_phase,
#         'mobile_coils_mag': mobile_coils_mag,
#         'mobile_coils_phase': mobile_coils_phase
#     }
    