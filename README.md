# Spectral Regularization Beyond Ridge Regression — revision working package

Ames Table 4 was rerun with 200 draws, seed 0, using the supplied train.csv. The selected tail starts at the one-based Picard index; Bonferroni adjustment uses all r candidate tails. Actual loss and Monte Carlo SE are reported alongside fixed-filter risk proxies. Tested ridge uses the same plug-in inputs.

Run with Python 3.9+ and numpy scipy pandas scikit-learn scikit-image:

    python tables3_4_ames.py --data train.csv --table 4 --draws 200
    python table6_exterior.py --reps 300
    python table5_sdid_mc.py --reps 500 --workers 4 --prop99 california_prop99.csv

Table 6 now includes ridge CV and a noise-free centered convex-hull distance (SLSQP, tolerance 1e-4 for classification). Full runs of Tables 5 and 6 did not finish within the execution limit. Their original results are marked provisional in the manuscript. Table 5 reconstructed calibration gives sigma=4.18 rather than 3.81. Tables 1–3 and 7 have not been rerun in this revision. Original README retained for provenance. Do not submit the working manuscript until the remaining empirical checks are resolved. Data are not bundled.
