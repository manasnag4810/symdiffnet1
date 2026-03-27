# SymDiffNet: Counterfactual Symmetry Learning for Reliable Midline Shift Estimation

This repository provides an anonymous reference implementation for the MICCAI 2026 submission:

**“SymDiffNet: Counterfactual Symmetry Learning for Reliable Midline Shift Estimation and Risk Assessment in Head CT”**

The code estimates:
- Scalar **midline shift (MLS)** in mm
- **Residual asymmetry maps**
- **Herniation risk probability**
- **Epistemic uncertainty** (evidential deep learning)

The method uses:
- Invertible Causal Symmetry Flow (ICSF)
- Counterfactual synthesis (Do(shift = 0))
- Symmetry-conditioned diffusion
- Evidential risk modeling

---
The result can be vizualized as:
<img src="https://github.com/manasnag4810/symdiffnet1/blob/main/result_vizual.png" width="400">


## Repository Structure
