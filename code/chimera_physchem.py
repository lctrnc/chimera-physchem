"""
Chimera-PhysChem: Dual-Alphabet ZStandard Compression + Multi-Scale Physicochemical SVD
for CPU-Only Alignment-Free Protein Function Classification.

Author:  Andrés Sebastián Pirolo (ORCID: 0009-0004-3899-1222)
Contact: lctrnc1@gmail.com
License: PolyForm Noncommercial License 1.0.0
         https://polyformproject.org/licenses/noncommercial/1.0.0

Notice:  This reference implementation is released under the PolyForm Noncommercial
         License 1.0.0 and formally establishes defensive prior art for dual-alphabet
         (raw 20-AA + reduced Murphy-10) class-specific ZStandard compression dictionaries
         fused with multi-scale physicochemical truncated SVD for protein classification.
         Commercial use requires written authorization from the author.
"""

from __future__ import annotations
import numpy as np
import zstandard as zstd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.linear_model import LogisticRegression

MURPHY10_TABLE = str.maketrans("LVIMCFYWAGSTPNQDEKRH", "LLLLFYYYAAAAPPPDDKKK")

KD_HYDRO = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}


def compute_biophysical_descriptors(seq: str) -> np.ndarray:
    """Compute 7 scale-invariant global biophysical and intrinsic-disorder descriptors."""
    L = max(len(seq), 1)
    gravy = sum(KD_HYDRO.get(c, 0.0) for c in seq) / L
    pos_c = (seq.count("K") + seq.count("R")) / L
    neg_c = (seq.count("D") + seq.count("E")) / L
    arom = (seq.count("F") + seq.count("W") + seq.count("Y")) / L
    hydro = sum(seq.count(c) for c in "LVIMF") / L
    disor = sum(seq.count(c) for c in "PEQSK") / L
    return np.array(
        [np.log1p(L), gravy, pos_c - neg_c, pos_c + neg_c, arom, hydro, disor],
        dtype=np.float32,
    )


class ChimeraPhysChemClassifier:
    """
    Leak-free hybrid CPU-only protein classifier combining:
      1) Multi-scale spectral branch: Raw AA 3-mer TF-IDF + SVD(120),
         Murphy-10 3/4-mer TF-IDF + SVD(100), and 7 biophysical descriptors.
      2) Dual-alphabet compression branch: class-specific ZStandard dictionaries
         trained strictly on training sequences in both raw 20-AA and Murphy-10
         reduced alphabets, emitting normalized compressed lengths and margins.
      3) Standardized L2-regularized multinomial logistic fusion head.
    """

    def __init__(
        self,
        svd_aa_dim: int = 120,
        svd_m10_dim: int = 100,
        max_features: int = 8000,
        dict_size: int = 32768,
        zstd_level: int = 3,
        C: float = 1.0,
        random_state: int = 42,
    ) -> None:
        self.svd_aa_dim = svd_aa_dim
        self.svd_m10_dim = svd_m10_dim
        self.max_features = max_features
        self.dict_size = dict_size
        self.zstd_level = zstd_level
        self.C = C
        self.random_state = random_state

        self.classes_: list[str] = []
        self.vec_aa_ = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 3), max_features=max_features, sublinear_tf=True
        )
        self.svd_aa_ = TruncatedSVD(n_components=svd_aa_dim, random_state=random_state)
        self.norm_aa_ = Normalizer()

        self.vec_m10_ = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 4), max_features=max_features, sublinear_tf=True
        )
        self.svd_m10_ = TruncatedSVD(n_components=svd_m10_dim, random_state=random_state)
        self.norm_m10_ = Normalizer()

        self.bp_scaler_ = StandardScaler()
        self.fusion_scaler_ = StandardScaler()
        self.clf_ = LogisticRegression(C=C, max_iter=500)
        self.dicts_aa_: dict[str, zstd.ZstdCompressor] = {}
        self.dicts_m10_: dict[str, zstd.ZstdCompressor] = {}

    def _fit_zstd_dicts(self, seqs: list[str], labels: np.ndarray) -> dict[str, zstd.ZstdCompressor]:
        dicts = {}
        for c in self.classes_:
            samples = [s.encode("ascii") for s, y in zip(seqs, labels) if y == c]
            if sum(len(x) for x in samples) < self.dict_size * 2:
                samples = samples * 4
            d = zstd.train_dictionary(self.dict_size, samples)
            dicts[c] = zstd.ZstdCompressor(level=self.zstd_level, dict_data=d)
        return dicts

    def _transform_zstd(self, seqs: list[str], dicts: dict[str, zstd.ZstdCompressor]) -> np.ndarray:
        k = len(self.classes_)
        feats = np.zeros((len(seqs), 2 * k), dtype=np.float32)
        for i, s in enumerate(seqs):
            b = s.encode("ascii")
            L = float(max(len(b), 1))
            ratios = np.array([len(dicts[c].compress(b)) / L for c in self.classes_], dtype=np.float32)
            feats[i, :k] = ratios
            feats[i, k:] = ratios - ratios.min()
        return feats

    def _extract_features(self, seqs: list[str], fit: bool = False, labels: np.ndarray | None = None) -> np.ndarray:
        m10_seqs = [s.translate(MURPHY10_TABLE) for s in seqs]
        if fit:
            assert labels is not None
            X_aa = self.norm_aa_.fit_transform(self.svd_aa_.fit_transform(self.vec_aa_.fit_transform(seqs)))
            X_m10 = self.norm_m10_.fit_transform(self.svd_m10_.fit_transform(self.vec_m10_.fit_transform(m10_seqs)))
            X_bp = self.bp_scaler_.fit_transform(np.vstack([compute_biophysical_descriptors(s) for s in seqs]))
            self.dicts_aa_ = self._fit_zstd_dicts(seqs, labels)
            self.dicts_m10_ = self._fit_zstd_dicts(m10_seqs, labels)
        else:
            X_aa = self.norm_aa_.transform(self.svd_aa_.transform(self.vec_aa_.transform(seqs)))
            X_m10 = self.norm_m10_.transform(self.svd_m10_.transform(self.vec_m10_.transform(m10_seqs)))
            X_bp = self.bp_scaler_.transform(np.vstack([compute_biophysical_descriptors(s) for s in seqs]))

        X_zaa = self._transform_zstd(seqs, self.dicts_aa_)
        X_zm10 = self._transform_zstd(m10_seqs, self.dicts_m10_)
        return np.hstack([X_aa, X_m10, X_bp, X_zaa, X_zm10]).astype(np.float32)

    def fit(self, seqs: list[str], labels: list[str] | np.ndarray) -> "ChimeraPhysChemClassifier":
        y = np.asarray(labels)
        self.classes_ = sorted(np.unique(y).tolist())
        X = self._extract_features(seqs, fit=True, labels=y)
        self.clf_.fit(self.fusion_scaler_.fit_transform(X), y)
        return self

    def predict(self, seqs: list[str]) -> np.ndarray:
        X = self._extract_features(seqs, fit=False)
        return self.clf_.predict(self.fusion_scaler_.transform(X))

    def predict_proba(self, seqs: list[str]) -> np.ndarray:
        X = self._extract_features(seqs, fit=False)
        return self.clf_.predict_proba(self.fusion_scaler_.transform(X))
