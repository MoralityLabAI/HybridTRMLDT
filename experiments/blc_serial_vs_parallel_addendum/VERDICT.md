# BLC-ADDENDUM Verdict — Serial Compaction vs Parallel MoL

- **Scope:** BLC capacity-allocation result (`HybridTRMLDT` #78 @ `0348398d` vs `CB26` @ `fda0e736`); strictly distinct from NanCloud routing.
- **DEV-Locked Log-Barrier Parameter:** `beta = 2.0` (`holdout_touched = False`).
- **2x Budget (`2,580,481` params, Combined K=3 N=156):** Unrestricted BLC A0=56.4% / A1=60.3% | Floor BLC A0=50.0% / A1=68.6% | Log-Barrier BLC A0=55.1% / A1=65.4% | Uniform Mag A0=50.0% / A1=76.9% | Scratch (700st)=66.7%.
- **4x Budget (`1,290,465` params, Combined K=3 N=156):** Unrestricted BLC A0=34.0% / A1=48.1% | Floor BLC A0=25.0% / A1=61.5% | Log-Barrier BLC A0=28.2% / A1=46.8% | Uniform Mag A0=10.3% / A1=68.6% | Scratch (700st)=24.4%.
- **Exact Symbolic Oracle Reference:** 100.0% across seen / OOD-topo / OOD-repair / OOD-K4 at `20,043` zstd bytes (`955.36x` MDL compression vs 5M TRM).
- **3D Z-Axis Frontier HV3D (param, Track A1):** Unrestricted BLC `0.13715`, Floor BLC `0.15675`, Log-Barrier BLC `0.13881`, Uniform Mag `0.19830`, Scratch `0.10812`.
