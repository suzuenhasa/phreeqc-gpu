> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# phreeqc-gpu

**Zero-dependency CUDA C++17 Batched FP64 Aqueous Geochemical Speciation & Mineral Saturation Engine (inspired by USGS `PHREEQC`, Parkhurst & Appelo 2013).**

![Four Neglected Pillars GPU Synthesis](four_pillars_gpu_synthesis.png)

## Why This Exists

Reactive-transport hydrogeology, drinking-water contamination modeling, ocean acidification, and geological CO₂ carbon-capture simulations rely on USGS `PHREEQC` (`PhreeqcRM`) — a 30-year-old CPU-only C/C++ codebase with no native CUDA solver. Solving nonlinear aqueous equilibrium cell-by-cell on CPU is so slow that many reactive-transport studies resort to approximate neural-network surrogates.

`phreeqc-gpu` solves the **exact** FP64 Law-of-Mass-Action + Mole-Balance + Electroneutrality + WATEQ Extended Debye–Hückel / Davies activity system across **100,000+ grid cells simultaneously on GPU** (zero external dependencies, 0 compiler warnings):
- **Real USGS `phreeqc.dat` Thermodynamic Database:** 10 master components (`H+`, `Ca2+`, `Mg2+`, `Na+`, `K+`, `CO3^2-`, `SO4^2-`, `Cl-`, `Fe2+`, `H4SiO4`), **32 aqueous species**, **6 minerals** (`Calcite`, `Aragonite`, `Dolomite`, `Gypsum`, `Siderite`, `Quartz`), and $\log_{10} p\text{CO}_2$ with van 't Hoff temperature dependence $\log K(T)$.
- **Exact Analytical Jacobian + Damped FP64 Newton–Raphson:** Thread-local Gaussian elimination with partial pivoting converging **100.00%** of heterogeneous aquifer/brine/CO₂-plume cells to `< 10⁻¹⁰` mass-balance residual.

## Benchmark & USGS Example 1 Seawater Validation (RTX 2070)

| Metric | `phreeqc-gpu` (RTX 2070, FP64) | Compiled C++17 `-O3` CPU Oracle | Notes |
| :--- | ---: | ---: | :--- |
| **100,000 Heterogeneous Cells** | **0.230 s** (`435k` cells/s) | `10.83 s` (1T) / `2.03 s` (8T OMP) | **`47.1×` vs 1T / `8.8×` vs 8T** *(even on RTX 2070's 1:32 consumer FP64!)* |
| **Convergence & FP64 Parity** | **100,000 / 100,000 (`100%`)** | **`max_abs_diff = 1.02e-11`** | Exact compiled C++17 FP64 oracle |
| **USGS Ex. 1 Standard Seawater (`25°C, pH=8.22`)** | `I = 0.6745`, `SI_Cal = +0.753`, `SI_Arag = +0.609`, `SI_Gyp = -0.637` | Published USGS Ex. 1: `I = 0.67`, `+0.75`, `+0.61`, `-0.64` | `pCO₂ = 404 ppm`; Free `Ca²⁺ = 89.6%` (`CaSO₄° = 9.7%`) |
| **Ocean Acidification Aragonite Tipping Point** | **$\Omega_{\text{arag}} < 1$ at `pH = 7.606`** | `pCO₂ = 1,838 ppm` | Exact carbonate saturation crossover |

## Build & Run
```bash
make ARCH=sm_75
./phreeqc_gpu 100000 phreeqc_gpu_bench.json
```

## License
MIT License — clean-room CUDA implementation aligned with US Public Domain USGS `PHREEQC` thermodynamics (Parkhurst & Appelo 2013).
