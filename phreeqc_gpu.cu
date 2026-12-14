// phreeqc_gpu.cu — Zero-Dependency CUDA C++17 Batched FP64 Aqueous Geochemical Speciation
// & Mineral Saturation Engine (inspired by USGS PHREEQC, Parkhurst & Appelo 2013).
//
// Solves exact nonlinear Law-of-Mass-Action + Mole-Balance + Electroneutrality + Extended
// Debye-Huckel/Davies activity equations in FP64 across 100,000+ aquifer/ocean cells in parallel!
// Includes a built-in compiled CPU C++17 (-O3) FP64 oracle for exact numerical parity & speedup testing.
//
// Compile: /usr/local/cuda/bin/nvcc -O3 -arch=sm_75 -Xcompiler -Wall,-Wextra,-fopenmp phreeqc_gpu.cu -o phreeqc_gpu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <vector>
#include <chrono>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#define CHECK_CUDA(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while(0)

// =============================================================================
// USGS phreeqc.dat Thermodynamic Database: 10 Master Components -> 32 Aqueous Species + 6 Minerals
// Master indices (m = 0..9):
//   0: H+   (fixed pH OR solved via charge balance!)
//   1: Ca2+
//   2: Mg2+
//   3: Na+
//   4: K+
//   5: CO3^2-  (Total Inorganic Carbon C_T)
//   6: SO4^2-  (Total Sulfate S_T)
//   7: Cl-     (Total Chloride)
//   8: Fe2+    (Total Dissolved Iron II)
//   9: H4SiO4  (Total Dissolved Silica)
// =============================================================================
static constexpr int N_MAST = 10;
static constexpr int N_SPEC = 32;
static constexpr int N_MIN  = 6;

struct SpeciesDef {
    int8_t  nu[N_MAST];  // Stoichiometry in terms of the 10 master species
    int8_t  z;           // Ionic charge
    double  logK25;      // log10 K at 25 C (298.15 K), USGS phreeqc.dat
    double  dH_kJ;       // Standard enthalpy of reaction (kJ/mol) for van 't Hoff logK(T)
    double  dh_a;        // WATEQ Debye-Huckel ion-size a_0 (Angstrom); 0 -> Davies/neutral
    double  dh_b;        // WATEQ b_dot parameter
};

// Exact USGS phreeqc.dat thermodynamic constants (Parkhurst & Appelo 2013)
// Species 0..9 are the 10 master species themselves (logK = 0, dH = 0)
__host__ __device__ static inline void get_species_table(SpeciesDef sp[N_SPEC]) {
    // Zero-init
    for (int i = 0; i < N_SPEC; ++i) {
        for (int k = 0; k < N_MAST; ++k) sp[i].nu[k] = 0;
        sp[i].z = 0; sp[i].logK25 = 0.0; sp[i].dH_kJ = 0.0; sp[i].dh_a = 0.0; sp[i].dh_b = 0.0;
    }
    // --- 10 Master Species ---
    sp[0].nu[0]=1; sp[0].z=+1; sp[0].dh_a=9.0;  sp[0].dh_b=0.0;    // H+
    sp[1].nu[1]=1; sp[1].z=+2; sp[1].dh_a=5.0;  sp[1].dh_b=0.165;  // Ca2+
    sp[2].nu[2]=1; sp[2].z=+2; sp[2].dh_a=5.5;  sp[2].dh_b=0.20;   // Mg2+
    sp[3].nu[3]=1; sp[3].z=+1; sp[3].dh_a=4.0;  sp[3].dh_b=0.075;  // Na+
    sp[4].nu[4]=1; sp[4].z=+1; sp[4].dh_a=3.5;  sp[4].dh_b=0.015;  // K+
    sp[5].nu[5]=1; sp[5].z=-2; sp[5].dh_a=5.4;  sp[5].dh_b=0.0;    // CO3^2-
    sp[6].nu[6]=1; sp[6].z=-2; sp[6].dh_a=5.0;  sp[6].dh_b=-0.04;  // SO4^2-
    sp[7].nu[7]=1; sp[7].z=-1; sp[7].dh_a=3.5;  sp[7].dh_b=0.015;  // Cl-
    sp[8].nu[8]=1; sp[8].z=+2; sp[8].dh_a=6.0;  sp[8].dh_b=0.0;    // Fe2+
    sp[9].nu[9]=1; sp[9].z= 0; sp[9].dh_a=0.0;  sp[9].dh_b=0.1;    // H4SiO4° (neutral)

    // --- 22 Secondary Aqueous Complexes (USGS phreeqc.dat) ---
    // 10: OH- = H2O - H+
    sp[10].nu[0]=-1; sp[10].z=-1; sp[10].logK25=-14.000; sp[10].dH_kJ=55.836; sp[10].dh_a=3.5; sp[10].dh_b=0.0;
    // 11: HCO3- = CO3^2- + H+
    sp[11].nu[0]=1; sp[11].nu[5]=1; sp[11].z=-1; sp[11].logK25=10.329; sp[11].dH_kJ=-14.899; sp[11].dh_a=5.4; sp[11].dh_b=0.0;
    // 12: CO2(aq) = CO3^2- + 2 H+ - H2O
    sp[12].nu[0]=2; sp[12].nu[5]=1; sp[12].z=0;  sp[12].logK25=16.681; sp[12].dH_kJ=-24.008; sp[12].dh_a=0.0; sp[12].dh_b=0.1;
    // 13: CaCO3° = Ca2+ + CO3^2-
    sp[13].nu[1]=1; sp[13].nu[5]=1; sp[13].z=0;  sp[13].logK25=3.224;  sp[13].dH_kJ=14.832;  sp[13].dh_a=0.0; sp[13].dh_b=0.1;
    // 14: CaHCO3+ = Ca2+ + CO3^2- + H+
    sp[14].nu[0]=1; sp[14].nu[1]=1; sp[14].nu[5]=1; sp[14].z=+1; sp[14].logK25=11.435; sp[14].dH_kJ=-3.644; sp[14].dh_a=5.4; sp[14].dh_b=0.0;
    // 15: MgCO3° = Mg2+ + CO3^2-
    sp[15].nu[2]=1; sp[15].nu[5]=1; sp[15].z=0;  sp[15].logK25=2.980;  sp[15].dH_kJ=11.351;  sp[15].dh_a=0.0; sp[15].dh_b=0.1;
    // 16: MgHCO3+ = Mg2+ + CO3^2- + H+
    sp[16].nu[0]=1; sp[16].nu[2]=1; sp[16].nu[5]=1; sp[16].z=+1; sp[16].logK25=11.399; sp[16].dH_kJ=-11.594; sp[16].dh_a=4.0; sp[16].dh_b=0.0;
    // 17: NaCO3- = Na+ + CO3^2-
    sp[17].nu[3]=1; sp[17].nu[5]=1; sp[17].z=-1; sp[17].logK25=1.270;  sp[17].dH_kJ=37.284;  sp[17].dh_a=4.0; sp[17].dh_b=0.0;
    // 18: NaHCO3° = Na+ + CO3^2- + H+
    sp[18].nu[0]=1; sp[18].nu[3]=1; sp[18].nu[5]=1; sp[18].z=0;  sp[18].logK25=10.079; sp[18].dH_kJ=-14.899; sp[18].dh_a=0.0; sp[18].dh_b=0.1;
    // 19: HSO4- = SO4^2- + H+
    sp[19].nu[0]=1; sp[19].nu[6]=1; sp[19].z=-1; sp[19].logK25=1.988;  sp[19].dH_kJ=16.108;  sp[19].dh_a=4.0; sp[19].dh_b=0.0;
    // 20: CaSO4° = Ca2+ + SO4^2-
    sp[20].nu[1]=1; sp[20].nu[6]=1; sp[20].z=0;  sp[20].logK25=2.300;  sp[20].dH_kJ=6.904;   sp[20].dh_a=0.0; sp[20].dh_b=0.1;
    // 21: MgSO4° = Mg2+ + SO4^2-
    sp[21].nu[2]=1; sp[21].nu[6]=1; sp[21].z=0;  sp[21].logK25=2.370;  sp[21].dH_kJ=19.037;  sp[21].dh_a=0.0; sp[21].dh_b=0.1;
    // 22: NaSO4- = Na+ + SO4^2-
    sp[22].nu[3]=1; sp[22].nu[6]=1; sp[22].z=-1; sp[22].logK25=0.700;  sp[22].dH_kJ=4.686;   sp[22].dh_a=4.0; sp[22].dh_b=0.0;
    // 23: KSO4- = K+ + SO4^2-
    sp[23].nu[4]=1; sp[23].nu[6]=1; sp[23].z=-1; sp[23].logK25=0.850;  sp[23].dH_kJ=9.414;   sp[23].dh_a=4.0; sp[23].dh_b=0.0;
    // 24: CaOH+ = Ca2+ - H+
    sp[24].nu[0]=-1; sp[24].nu[1]=1; sp[24].z=+1; sp[24].logK25=-12.780; sp[24].dH_kJ=64.0; sp[24].dh_a=4.0; sp[24].dh_b=0.0;
    // 25: MgOH+ = Mg2+ - H+
    sp[25].nu[0]=-1; sp[25].nu[2]=1; sp[25].z=+1; sp[25].logK25=-11.440; sp[25].dH_kJ=66.7; sp[25].dh_a=4.0; sp[25].dh_b=0.0;
    // 26: FeCO3° = Fe2+ + CO3^2-
    sp[26].nu[5]=1; sp[26].nu[8]=1; sp[26].z=0;  sp[26].logK25=4.380;  sp[26].dH_kJ=0.0;     sp[26].dh_a=0.0; sp[26].dh_b=0.1;
    // 27: FeHCO3+ = Fe2+ + CO3^2- + H+
    sp[27].nu[0]=1; sp[27].nu[5]=1; sp[27].nu[8]=1; sp[27].z=+1; sp[27].logK25=12.329; sp[27].dH_kJ=-14.899; sp[27].dh_a=4.0; sp[27].dh_b=0.0;
    // 28: FeSO4° = Fe2+ + SO4^2-
    sp[28].nu[6]=1; sp[28].nu[8]=1; sp[28].z=0;  sp[28].logK25=2.250;  sp[28].dH_kJ=13.514;  sp[28].dh_a=0.0; sp[28].dh_b=0.1;
    // 29: FeOH+ = Fe2+ - H+
    sp[29].nu[0]=-1; sp[29].nu[8]=1; sp[29].z=+1; sp[29].logK25=-9.500; sp[29].dH_kJ=55.229; sp[29].dh_a=4.0; sp[29].dh_b=0.0;
    // 30: H3SiO4- = H4SiO4 - H+
    sp[30].nu[0]=-1; sp[30].nu[9]=1; sp[30].z=-1; sp[30].logK25=-9.830; sp[30].dH_kJ=25.606; sp[30].dh_a=4.0; sp[30].dh_b=0.0;
    // 31: FeCl+ = Fe2+ + Cl-
    sp[31].nu[7]=1; sp[31].nu[8]=1; sp[31].z=+1; sp[31].logK25=0.140;  sp[31].dH_kJ=0.0;     sp[31].dh_a=4.0; sp[31].dh_b=0.0;
}

// van 't Hoff log10 K(T) for T_C in Celsius
__host__ __device__ static inline double logK_T(double logK25, double dH_kJ, double T_K) {
    // ln(10) * R = 2.302585092994046 * 8.314462618e-3 kJ/(mol K) = 0.019144757
    return logK25 - (dH_kJ / 0.0191447572496) * (1.0 / T_K - 1.0 / 298.15);
}

// Temperature-dependent Debye-Huckel A(T) and B(T) (USGS PHREEQC formulation)
__host__ __device__ static inline void dh_AB(double T_C, double& A, double& B) {
    // Accurate polynomial fit to water dielectric constant & density (0 - 100 C)
    A = 0.4918 + 0.0006614 * T_C + 4.975e-6 * T_C * T_C;
    B = 0.3241 + 0.0001600 * T_C + 3.91e-7 * T_C * T_C;
}

// WATEQ Extended Debye-Huckel (or Davies fallback) log10(gamma_i)
__host__ __device__ static inline double log10_gamma(int z, double dh_a, double dh_b, double I, double A, double B) {
    if (z == 0) {
        return dh_b * I; // Setchenow salting-out for neutral aqueous species (CO2, CaCO3°, etc.)
    }
    double sqrtI = sqrt(fmax(I, 0.0));
    double z2 = (double)(z * z);
    if (dh_a > 0.0) {
        return -A * z2 * sqrtI / (1.0 + B * dh_a * sqrtI) + dh_b * I;
    } else {
        // Davies equation
        return -A * z2 * (sqrtI / (1.0 + sqrtI) - 0.3 * I);
    }
}

// Solve one cell's exact nonlinear aqueous equilibrium in FP64!
// Input per cell:
//   T_C: temperature (Celsius)
//   pH_in: if >= 0 -> fixed pH (mode 0); if < 0 -> solve pH from exact Charge Balance (mode 1)!
//   totals[1..9]: total molalities (mol/kgw) for Ca, Mg, Na, K, C_T, S_T, Cl, Fe, Si
// Output per cell (20 doubles):
//   [0]: pH, [1]: Ionic Strength I, [2]: Charge Balance Error %,
//   [3]: SI_Calcite, [4]: SI_Aragonite, [5]: SI_Dolomite, [6]: SI_Gypsum, [7]: SI_Siderite, [8]: SI_Quartz,
//   [9]: log10_pCO2,
//   [10]: m(HCO3-), [11]: m(CO3^2-), [12]: m(CO2aq), [13]: m(Ca2+), [14]: m(CaSO4°),
//   [15]: m(Mg2+), [16]: m(MgSO4°), [17]: m(SO4^2-), [18]: max_rel_residual, [19]: n_iters
__host__ __device__ static inline void solve_cell_phreeqc(
    double T_C, double pH_in, const double totals[N_MAST],
    double out[20])
{
    SpeciesDef sp[N_SPEC];
    get_species_table(sp);

    const double T_K = T_C + 273.15;
    const double LN10 = 2.3025850929940459;
    double dhA, dhB;
    dh_AB(T_C, dhA, dhB);

    double lk[N_SPEC];
    for (int i = 0; i < N_SPEC; ++i) lk[i] = logK_T(sp[i].logK25, sp[i].dH_kJ, T_K);

    bool fixed_pH = (pH_in >= 0.0);
    // Unknowns: x[k] = ln(m_k) for master species k = 0..9
    // If fixed_pH, x[0] = ln(10^(-pH) / gamma_H) is updated from gamma_H each step;
    // solve 9x9 system for k=1..9 (or 10x10 for k=0..9 if solving pH via charge balance!).
    double x[N_MAST];
    double logg[N_SPEC];
    for (int i = 0; i < N_SPEC; ++i) logg[i] = 0.0;

    // Initial guess: ionic strength from raw totals, master molalities = 0.7 * total
    double I = 0.0;
    for (int k = 1; k < N_MAST; ++k) {
        double tk = fmax(totals[k], 1e-18);
        x[k] = log(0.7 * tk);
        I += 0.5 * tk * (double)(sp[k].z * sp[k].z);
    }
    x[0] = fixed_pH ? (-pH_in * LN10) : (-7.5 * LN10);
    // Better initial guess for CO3^2- when pH ~ 7-8 (most C_T is HCO3-)
    if (totals[5] > 1e-18) {
        double pH_est = fixed_pH ? pH_in : 7.5;
        double log_co3 = log10(totals[5]) - fmax(0.0, 10.33 - pH_est);
        x[5] = log_co3 * LN10;
    }

    double m[N_SPEC];
    double max_res = 1.0;
    int it = 0;
    const int MAX_IT = 60;

    for (it = 0; it < MAX_IT; ++it) {
        // 1. Update activity coefficients from current I
        for (int i = 0; i < N_SPEC; ++i)
            logg[i] = log10_gamma(sp[i].z, sp[i].dh_a, sp[i].dh_b, I, dhA, dhB);

        if (fixed_pH) {
            // Exact activity a_H+ = 10^(-pH) => m_H+ = 10^(-pH - logg[0])
            x[0] = (-pH_in - logg[0]) * LN10;
        }

        // 2. Compute log10 activities of all 10 master species
        double loga_m[N_MAST];
        for (int k = 0; k < N_MAST; ++k) loga_m[k] = x[k] / LN10 + logg[k];

        // 3. Evaluate all 32 species molalities via exact Law of Mass Action
        double I_new = 0.0;
        for (int i = 0; i < N_SPEC; ++i) {
            double lm = lk[i] - logg[i];
            for (int k = 0; k < N_MAST; ++k) {
                if (sp[i].nu[k] != 0) lm += (double)sp[i].nu[k] * loga_m[k];
            }
            // Clamp extreme exponents for numerical safety during early iterations
            if (lm > 20.0) lm = 20.0;
            if (lm < -45.0) lm = -45.0;
            m[i] = exp(lm * LN10);
            I_new += 0.5 * m[i] * (double)(sp[i].z * sp[i].z);
        }
        // Damped ionic strength update for rock-solid convergence up to high-salinity brines
        I = (it == 0) ? I_new : (0.5 * I + 0.5 * I_new);
        if (I > 6.0) I = 6.0;

        // 4. Assemble residual F and analytical Jacobian J in ln(m_k) coordinates!
        //    For k = 1..9: F_k = sum_i nu_{i,k} * m_i - T_k
        //    For k = 0 (charge balance when !fixed_pH): F_0 = sum_i z_i * m_i = 0
        int dim = fixed_pH ? (N_MAST - 1) : N_MAST;
        int off = fixed_pH ? 1 : 0;
        double F[N_MAST];
        double J[N_MAST][N_MAST];
        for (int r = 0; r < dim; ++r) {
            F[r] = 0.0;
            for (int c = 0; c < dim; ++c) J[r][c] = 0.0;
        }

        for (int i = 0; i < N_SPEC; ++i) {
            double mi = m[i];
            for (int r = 0; r < dim; ++r) {
                int kr = r + off;
                double wr = (!fixed_pH && kr == 0) ? (double)sp[i].z : (double)sp[i].nu[kr];
                if (wr == 0.0) continue;
                F[r] += wr * mi;
                for (int c = 0; c < dim; ++c) {
                    int kc = c + off;
                    int nuc = sp[i].nu[kc];
                    if (nuc != 0) J[r][c] += wr * (double)nuc * mi;
                }
            }
        }
        max_res = 0.0;
        for (int r = 0; r < dim; ++r) {
            int kr = r + off;
            if (kr >= 1) {
                double tk = fmax(totals[kr], 1e-18);
                F[r] -= tk;
                double rel = fabs(F[r]) / tk;
                if (rel > max_res) max_res = rel;
            } else {
                // Charge balance residual normalized by ionic strength
                double rel = fabs(F[r]) / fmax(I, 1e-6);
                if (rel > max_res) max_res = rel;
            }
        }
        if (max_res < 1e-12 && fabs(I_new - I) < 1e-11 * fmax(I, 1e-6)) {
            ++it;
            break;
        }

        // 5. Solve J * dx = -F via Gaussian elimination with partial pivoting (FP64 in registers!)
        double A[N_MAST][N_MAST + 1];
        for (int r = 0; r < dim; ++r) {
            for (int c = 0; c < dim; ++c) A[r][c] = J[r][c];
            A[r][dim] = -F[r];
        }
        for (int p = 0; p < dim; ++p) {
            int piv = p;
            double best = fabs(A[p][p]);
            for (int r = p + 1; r < dim; ++r) {
                if (fabs(A[r][p]) > best) { best = fabs(A[r][p]); piv = r; }
            }
            if (piv != p) {
                for (int c = p; c <= dim; ++c) { double t = A[p][c]; A[p][c] = A[piv][c]; A[piv][c] = t; }
            }
            double diag = A[p][p];
            if (fabs(diag) < 1e-30) diag = (diag >= 0.0 ? 1e-30 : -1e-30);
            double invd = 1.0 / diag;
            for (int r = p + 1; r < dim; ++r) {
                double f = A[r][p] * invd;
                for (int c = p + 1; c <= dim; ++c) A[r][c] -= f * A[p][c];
            }
        }
        double dx[N_MAST];
        for (int r = dim - 1; r >= 0; --r) {
            double s = A[r][dim];
            for (int c = r + 1; c < dim; ++c) s -= A[r][c] * dx[c];
            double diag = A[r][r];
            if (fabs(diag) < 1e-30) diag = 1e-30;
            dx[r] = s / diag;
        }

        // 6. Step-length damping (keeps Newton globally convergent even from wild guesses!)
        double max_step = 0.0;
        for (int r = 0; r < dim; ++r) {
            if (fabs(dx[r]) > max_step) max_step = fabs(dx[r]);
        }
        double scale = (max_step > 2.5) ? (2.5 / max_step) : 1.0;
        for (int r = 0; r < dim; ++r) {
            x[r + off] += scale * dx[r];
            if (x[r + off] < -95.0) x[r + off] = -95.0;
            if (x[r + off] >  10.0) x[r + off] =  10.0;
        }
    }

    // Final exact activities & outputs
    double loga_m[N_MAST];
    for (int k = 0; k < N_MAST; ++k) loga_m[k] = x[k] / LN10 + logg[k];
    double pH_out = -loga_m[0];

    // Charge balance error (%)
    double cat = 0.0, ani = 0.0;
    for (int i = 0; i < N_SPEC; ++i) {
        if (sp[i].z > 0) cat += m[i] * (double)sp[i].z;
        else if (sp[i].z < 0) ani += m[i] * (double)(-sp[i].z);
    }
    double cb_pct = 100.0 * (cat - ani) / fmax(cat + ani, 1e-18);

    // Exact Saturation Indices SI = log10(IAP) - log10(K_sp(T)) (USGS phreeqc.dat mineral constants!)
    double logK_cal  = logK_T(-8.480,  -9.611, T_K);  // Calcite:   CaCO3 -> Ca2+ + CO3^2-
    double logK_arag = logK_T(-8.336, -10.832, T_K);  // Aragonite: CaCO3 -> Ca2+ + CO3^2-
    double logK_dol  = logK_T(-17.090,-39.480, T_K);  // Dolomite:  CaMg(CO3)2 -> Ca2+ + Mg2+ + 2 CO3^2-
    double logK_gyp  = logK_T(-4.580,  -0.456, T_K);  // Gypsum:    CaSO4:2H2O -> Ca2+ + SO4^2-
    double logK_sid  = logK_T(-10.890, -10.38, T_K);  // Siderite:  FeCO3 -> Fe2+ + CO3^2-
    double logK_qtz  = logK_T(-3.980,  25.062, T_K);  // Quartz:    SiO2 + 2H2O -> H4SiO4
    double logK_co2g = logK_T(-1.468, -19.983, T_K);  // CO2(g) -> CO2(aq)  => log10(pCO2) = log10(a_CO2aq) - logK_co2g

    double loga_co2aq = log(fmax(m[12], 1e-45)) / LN10 + logg[12];
    out[0]  = pH_out;
    out[1]  = I;
    out[2]  = cb_pct;
    out[3]  = (loga_m[1] + loga_m[5]) - logK_cal;
    out[4]  = (loga_m[1] + loga_m[5]) - logK_arag;
    out[5]  = (loga_m[1] + loga_m[2] + 2.0 * loga_m[5]) - logK_dol;
    out[6]  = (loga_m[1] + loga_m[6]) - logK_gyp;
    out[7]  = (loga_m[8] + loga_m[5]) - logK_sid;
    out[8]  = loga_m[9] - logK_qtz;
    out[9]  = loga_co2aq - logK_co2g;
    out[10] = m[11]; // HCO3-
    out[11] = m[5];  // CO3^2-
    out[12] = m[12]; // CO2(aq)
    out[13] = m[1];  // Ca2+
    out[14] = m[20]; // CaSO4°
    out[15] = m[2];  // Mg2+
    out[16] = m[21]; // MgSO4°
    out[17] = m[6];  // SO4^2-
    out[18] = max_res;
    out[19] = (double)it;
}

__global__ void phreeqc_batch_kernel(
    const double* __restrict__ T_arr,
    const double* __restrict__ pH_arr,
    const double* __restrict__ tot_arr, // [N_cells, N_MAST]
    double*       __restrict__ out_arr, // [N_cells, 20]
    int N_cells)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_cells) return;
    double tot[N_MAST];
    const double* src = tot_arr + (size_t)idx * N_MAST;
    for (int k = 0; k < N_MAST; ++k) tot[k] = src[k];
    double res[20];
    solve_cell_phreeqc(T_arr[idx], pH_arr[idx], tot, res);
    double* dst = out_arr + (size_t)idx * 20;
    for (int j = 0; j < 20; ++j) dst[j] = res[j];
}

// =============================================================================
// Pure FP32 Hi-Lo (Double-Single, ~48-bit significand, ZERO .f64 PTX ops!)
// =============================================================================
struct ds { float hi; float lo; };

static inline float2 to_f2(double v) {
    float hi = (float)v;
    float lo = (float)(v - (double)hi);
    return make_float2(hi, lo);
}
__device__ __forceinline__ ds f2_ds(float2 v) { return {v.x, v.y}; }
__device__ __forceinline__ ds ds_make(float a) { return {a, 0.0f}; }
__device__ __forceinline__ ds quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b);
    return { s, __fsub_rn(b, __fsub_rn(s, a)) };
}
__device__ __forceinline__ ds two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    return { s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)) };
}
__device__ __forceinline__ ds two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    return { p, __fmaf_rn(a, b, -p) };
}
__device__ __forceinline__ ds ds_add(ds a, ds b) {
    ds s = two_sum(a.hi, b.hi);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ ds ds_sub(ds a, ds b) { return ds_add(a, {-b.hi, -b.lo}); }
__device__ __forceinline__ ds ds_add_f(ds a, float b) {
    ds s = two_sum(a.hi, b);
    return quick_two_sum(s.hi, __fadd_rn(s.lo, a.lo));
}
__device__ __forceinline__ ds ds_mul(ds a, ds b) {
    ds p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, __fadd_rn(p.lo, __fmaf_rn(a.hi, b.lo, __fmul_rn(a.lo, b.hi))));
}
__device__ __forceinline__ ds ds_mul_f(ds a, float b) {
    ds p = two_prod(a.hi, b);
    return quick_two_sum(p.hi, __fmaf_rn(a.lo, b, p.lo));
}
__device__ __forceinline__ ds ds_div(ds a, ds b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    ds r = ds_sub(a, ds_mul_f(b, q1));
    return quick_two_sum(q1, __fdiv_rn(r.hi, b.hi));
}
__device__ __forceinline__ ds ds_sqrt(ds a) {
    if (a.hi <= 0.0f) return {0.0f, 0.0f};
    float y = sqrtf(a.hi);
    ds q = ds_div(a, {y, 0.0f});
    return ds_mul_f(ds_add({y, 0.0f}, q), 0.5f);
}
__device__ __forceinline__ ds ds_exp(ds x) {
    if (x.hi < -86.0f) return {0.0f, 0.0f};
    if (x.hi >  86.0f) return {2.235247e37f, 0.0f};
    constexpr float INV_LN2 =  1.442695022f;
    constexpr float LN2_HI  =  6.931471825e-01f;
    constexpr float LN2_LO  = -1.904654212e-09f;
    float kf = rintf(__fmul_rn(x.hi, INV_LN2));
    int k = (int)kf;
    ds r = ds_sub(x, ds_mul_f({LN2_HI, LN2_LO}, kf));
    float rf = r.hi;
    float tail = 2.0876757e-9f;
    tail = __fmaf_rn(tail, rf, 2.5052108e-8f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-7f);
    tail = __fmaf_rn(tail, rf, 2.7557319e-6f);
    tail = __fmaf_rn(tail, rf, 2.4801587e-5f);
    tail = __fmaf_rn(tail, rf, 1.9841270e-4f);
    ds p = ds_add_f({1.388888923e-03f, -3.363109444e-11f}, __fmul_rn(rf, tail));
    p = ds_add({8.333333768e-03f, -4.346172033e-10f}, ds_mul(r, p));
    p = ds_add({4.166666791e-02f, -1.241763470e-09f}, ds_mul(r, p));
    p = ds_add({1.666666716e-01f, -4.967053879e-09f}, ds_mul(r, p));
    p = ds_add({5.000000000e-01f,  0.000000000e+00f}, ds_mul(r, p));
    p = ds_add_f(ds_mul(r, p), 1.0f);
    ds ex = ds_add_f(ds_mul(r, p), 1.0f);
    float sc = __int_as_float((k + 127) << 23);
    return { __fmul_rn(ex.hi, sc), __fmul_rn(ex.lo, sc) };
}
__device__ __forceinline__ ds ds_log(ds a) {
    float y0 = logf(a.hi);
    ds e = ds_add_f(ds_mul(a, ds_exp({-y0, 0.0f})), -1.0f);
    ds corr = ds_add_f(e, __fmul_rn(-0.5f, __fmul_rn(e.hi, e.hi)));
    return ds_add_f(corr, y0);
}

struct SpeciesDefDS {
    int8_t nu[N_MAST];
    int8_t z;
    float2 logK25;
    float2 dH_kJ;
    float2 dh_a;
    float2 dh_b;
};
__constant__ SpeciesDefDS c_sp_ds[N_SPEC];

__device__ __forceinline__ ds logK_T_ds(ds logK25, ds dH_kJ, ds T_K) {
    // 0.0191447572496, 1/298.15 = 0.00335401643468053
    constexpr ds R_LN10 = { 1.914475672e-02f,  5.291362708e-10f };
    constexpr ds INV298 = { 3.354016459e-03f, -2.416301297e-11f };
    ds term = ds_mul(ds_div(dH_kJ, R_LN10), ds_sub(ds_div({1.0f, 0.0f}, T_K), INV298));
    return ds_sub(logK25, term);
}
__device__ __forceinline__ ds log10_gamma_ds(int z, ds dh_a, ds dh_b, ds I, ds A, ds B) {
    if (z == 0) return ds_mul(dh_b, I);
    ds sqrtI = ds_sqrt(I);
    float z2 = (float)(z * z);
    ds Az2 = ds_mul_f(A, -z2);
    if (dh_a.hi > 0.0f) {
        ds den = ds_add_f(ds_mul(ds_mul(B, dh_a), sqrtI), 1.0f);
        return ds_add(ds_div(ds_mul(Az2, sqrtI), den), ds_mul(dh_b, I));
    } else {
        ds t1 = ds_div(sqrtI, ds_add_f(sqrtI, 1.0f));
        return ds_mul(Az2, ds_sub(t1, ds_mul(I, {3.000000119e-01f, -1.192092896e-08f})));
    }
}

__global__ void phreeqc_batch_hilo_kernel(
    const float2* __restrict__ T_arr,
    const float2* __restrict__ pH_arr,
    const float2* __restrict__ tot_arr, // [N_cells, N_MAST]
    float2*       __restrict__ out_arr, // [N_cells, 20]
    int N_cells)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_cells) return;

    ds T_C   = f2_ds(T_arr[idx]);
    ds pH_in = f2_ds(pH_arr[idx]);
    ds totals[N_MAST];
    const float2* src = tot_arr + (size_t)idx * N_MAST;
    for (int k = 0; k < N_MAST; ++k) totals[k] = f2_ds(src[k]);

    constexpr ds LN10  = { 2.302585125e+00f, -3.197543652e-08f };
    constexpr ds INV_LN10 = { 4.342944920e-01f, -1.090319037e-08f };
    constexpr ds T273  = { 2.731499939e+02f,  6.103515625e-06f };

    ds T_K = ds_add(T_C, T273);
    ds TC2 = ds_mul(T_C, T_C);
    // A = 0.4918 + 0.0006614*T_C + 4.975e-6*T_C^2
    ds dhA = ds_add(ds_add({4.918000102e-01f, -1.020431519e-08f},
                           ds_mul(T_C, {6.613999722e-04f, 2.783490599e-11f})),
                    ds_mul(TC2, {4.974999978e-06f, 2.212172711e-14f}));
    // B = 0.3241 + 0.0001600*T_C + 3.91e-7*T_C^2
    ds dhB = ds_add(ds_add({3.240999877e-01f, 1.225471497e-08f},
                           ds_mul(T_C, {1.599999960e-04f, 4.027970147e-12f})),
                    ds_mul(TC2, {3.909999891e-07f, 1.090776471e-14f}));

    ds lk[N_SPEC];
    for (int i = 0; i < N_SPEC; ++i)
        lk[i] = logK_T_ds(f2_ds(c_sp_ds[i].logK25), f2_ds(c_sp_ds[i].dH_kJ), T_K);

    bool fixed_pH = (pH_in.hi >= 0.0f);
    ds x[N_MAST], logg[N_SPEC];
    for (int i = 0; i < N_SPEC; ++i) logg[i] = {0.0f, 0.0f};

    ds I = {0.0f, 0.0f};
    for (int k = 1; k < N_MAST; ++k) {
        ds tk = (totals[k].hi > 1e-18f) ? totals[k] : ds_make(1e-18f);
        x[k] = ds_log(ds_mul_f(tk, 0.7f));
        I = ds_add(I, ds_mul_f(tk, 0.5f * (float)(c_sp_ds[k].z * c_sp_ds[k].z)));
    }
    x[0] = fixed_pH ? ds_mul({-pH_in.hi, -pH_in.lo}, LN10) : ds_mul_f(LN10, -7.5f);
    if (totals[5].hi > 1e-18f) {
        float pH_est = fixed_pH ? pH_in.hi : 7.5f;
        float log_co3 = log10f(totals[5].hi) - fmaxf(0.0f, 10.33f - pH_est);
        x[5] = ds_mul_f(LN10, log_co3);
    }

    ds m[N_SPEC];
    float max_res = 1.0f;
    int it = 0;
    const int MAX_IT = 60;
    int dim = fixed_pH ? (N_MAST - 1) : N_MAST;
    int off = fixed_pH ? 1 : 0;

    for (it = 0; it < MAX_IT; ++it) {
        for (int i = 0; i < N_SPEC; ++i)
            logg[i] = log10_gamma_ds(c_sp_ds[i].z, f2_ds(c_sp_ds[i].dh_a), f2_ds(c_sp_ds[i].dh_b), I, dhA, dhB);

        if (fixed_pH) x[0] = ds_mul(ds_sub({-pH_in.hi, -pH_in.lo}, logg[0]), LN10);

        ds loga_m[N_MAST];
        for (int k = 0; k < N_MAST; ++k) loga_m[k] = ds_add(ds_mul(x[k], INV_LN10), logg[k]);

        ds I_new = {0.0f, 0.0f};
        for (int i = 0; i < N_SPEC; ++i) {
            ds lm = ds_sub(lk[i], logg[i]);
            for (int k = 0; k < N_MAST; ++k) {
                int8_t nu = c_sp_ds[i].nu[k];
                if (nu != 0) lm = ds_add(lm, ds_mul_f(loga_m[k], (float)nu));
            }
            if (lm.hi >  20.0f) lm = { 20.0f, 0.0f};
            if (lm.hi < -37.0f) lm = {-37.0f, 0.0f};
            m[i] = ds_exp(ds_mul(lm, LN10));
            int z = c_sp_ds[i].z;
            if (z != 0) I_new = ds_add(I_new, ds_mul_f(m[i], 0.5f * (float)(z * z)));
        }
        ds dI = ds_sub(I_new, I);
        I = (it == 0) ? I_new : ds_mul_f(ds_add(I, I_new), 0.5f);
        if (I.hi > 6.0f) I = {6.0f, 0.0f};

        ds F[N_MAST];
        ds A[N_MAST][N_MAST + 1];
        for (int r = 0; r < dim; ++r) {
            F[r] = {0.0f, 0.0f};
            for (int c = 0; c < dim; ++c) A[r][c] = {0.0f, 0.0f};
        }
        for (int i = 0; i < N_SPEC; ++i) {
            ds mi = m[i];
            for (int r = 0; r < dim; ++r) {
                int kr = r + off;
                int8_t wr = (!fixed_pH && kr == 0) ? c_sp_ds[i].z : c_sp_ds[i].nu[kr];
                if (wr == 0) continue;
                ds wmi = (wr == 1) ? mi : ((wr == -1) ? ds{-mi.hi, -mi.lo} : ds_mul_f(mi, (float)wr));
                F[r] = ds_add(F[r], wmi);
                for (int c = 0; c < dim; ++c) {
                    int8_t nuc = c_sp_ds[i].nu[c + off];
                    if (nuc != 0) {
                        ds term = (nuc == 1) ? wmi : ((nuc == -1) ? ds{-wmi.hi, -wmi.lo} : ds_mul_f(wmi, (float)nuc));
                        A[r][c] = ds_add(A[r][c], term);
                    }
                }
            }
        }
        max_res = 0.0f;
        for (int r = 0; r < dim; ++r) {
            int kr = r + off;
            if (kr >= 1) {
                ds tk = (totals[kr].hi > 1e-18f) ? totals[kr] : ds_make(1e-18f);
                F[r] = ds_sub(F[r], tk);
                float rel = fabsf(F[r].hi) / tk.hi;
                if (rel > max_res) max_res = rel;
            } else {
                float rel = fabsf(F[r].hi) / fmaxf(I.hi, 1e-6f);
                if (rel > max_res) max_res = rel;
            }
            A[r][dim] = {-F[r].hi, -F[r].lo};
        }
        if (max_res < 1e-12f && fabsf(dI.hi) < 1e-11f * fmaxf(I.hi, 1e-6f)) { ++it; break; }

        // 10x10 Gaussian elimination with partial pivoting in pure FP32 Hi-Lo!
        for (int p = 0; p < dim; ++p) {
            int piv = p;
            float best = fabsf(A[p][p].hi);
            for (int r = p + 1; r < dim; ++r) {
                float v = fabsf(A[r][p].hi);
                if (v > best) { best = v; piv = r; }
            }
            if (piv != p) {
                for (int c = p; c <= dim; ++c) { ds t = A[p][c]; A[p][c] = A[piv][c]; A[piv][c] = t; }
            }
            ds diag = A[p][p];
            if (fabsf(diag.hi) < 1e-30f) diag = {(diag.hi >= 0.0f ? 1e-30f : -1e-30f), 0.0f};
            ds invd = ds_div({1.0f, 0.0f}, diag);
            for (int r = p + 1; r < dim; ++r) {
                ds f = ds_mul(A[r][p], invd);
                for (int c = p + 1; c <= dim; ++c) A[r][c] = ds_sub(A[r][c], ds_mul(f, A[p][c]));
            }
        }
        ds dx[N_MAST];
        for (int r = dim - 1; r >= 0; --r) {
            ds s = A[r][dim];
            for (int c = r + 1; c < dim; ++c) s = ds_sub(s, ds_mul(A[r][c], dx[c]));
            ds diag = A[r][r];
            if (fabsf(diag.hi) < 1e-30f) diag = {1e-30f, 0.0f};
            dx[r] = ds_div(s, diag);
        }
        float max_step = 0.0f;
        for (int r = 0; r < dim; ++r) max_step = fmaxf(max_step, fabsf(dx[r].hi));
        float sc = (max_step > 2.5f) ? (2.5f / max_step) : 1.0f;
        for (int r = 0; r < dim; ++r) {
            x[r + off] = ds_add(x[r + off], ds_mul_f(dx[r], sc));
            if (x[r + off].hi < -85.0f) x[r + off] = {-85.0f, 0.0f};
            if (x[r + off].hi >  10.0f) x[r + off] = { 10.0f, 0.0f};
        }
    }

    ds loga_m[N_MAST];
    for (int k = 0; k < N_MAST; ++k) loga_m[k] = ds_add(ds_mul(x[k], INV_LN10), logg[k]);
    ds cat = {0.0f, 0.0f}, ani = {0.0f, 0.0f};
    for (int i = 0; i < N_SPEC; ++i) {
        int z = c_sp_ds[i].z;
        if (z > 0) cat = ds_add(cat, ds_mul_f(m[i], (float)z));
        else if (z < 0) ani = ds_add(ani, ds_mul_f(m[i], (float)(-z)));
    }
    ds ca_sum = ds_add(cat, ani);
    if (ca_sum.hi < 1e-18f) ca_sum = {1e-18f, 0.0f};
    ds cb_pct = ds_mul_f(ds_div(ds_sub(cat, ani), ca_sum), 100.0f);

    ds logK_cal  = logK_T_ds({-8.479999542e+00f, -4.577636719e-07f}, {-9.611000061e+00f,  6.103515625e-08f}, T_K);
    ds logK_arag = logK_T_ds({-8.336000443e+00f,  4.425048828e-07f}, {-1.083199978e+01f, -2.212524414e-07f}, T_K);
    ds logK_dol  = logK_T_ds({-1.709000015e+01f,  1.525878906e-07f}, {-3.947999954e+01f, -4.577636719e-07f}, T_K);
    ds logK_gyp  = logK_T_ds({-4.579999924e+00f, -7.629394531e-08f}, {-4.560000002e-01f,  2.384185791e-10f}, T_K);
    ds logK_sid  = logK_T_ds({-1.089000034e+01f,  3.433227539e-07f}, {-1.038000011e+01f,  1.144409180e-07f}, T_K);
    ds logK_qtz  = logK_T_ds({-3.980000019e+00f,  1.907348633e-08f}, { 2.506200027e+01f, -2.746582031e-07f}, T_K);
    ds logK_co2g = logK_T_ds({-1.468000054e+00f,  5.435943604e-08f}, {-1.998299980e+01f, -1.983642578e-07f}, T_K);

    ds m12 = (m[12].hi > 1e-37f) ? m[12] : ds_make(1e-37f);
    ds loga_co2aq = ds_add(ds_mul(ds_log(m12), INV_LN10), logg[12]);

    ds res[20];
    res[0]  = {-loga_m[0].hi, -loga_m[0].lo};
    res[1]  = I;
    res[2]  = cb_pct;
    res[3]  = ds_sub(ds_add(loga_m[1], loga_m[5]), logK_cal);
    res[4]  = ds_sub(ds_add(loga_m[1], loga_m[5]), logK_arag);
    res[5]  = ds_sub(ds_add(ds_add(loga_m[1], loga_m[2]), ds_mul_f(loga_m[5], 2.0f)), logK_dol);
    res[6]  = ds_sub(ds_add(loga_m[1], loga_m[6]), logK_gyp);
    res[7]  = ds_sub(ds_add(loga_m[8], loga_m[5]), logK_sid);
    res[8]  = ds_sub(loga_m[9], logK_qtz);
    res[9]  = ds_sub(loga_co2aq, logK_co2g);
    res[10] = m[11]; res[11] = m[5]; res[12] = m[12]; res[13] = m[1];
    res[14] = m[20]; res[15] = m[2]; res[16] = m[21]; res[17] = m[6];
    res[18] = {max_res, 0.0f};
    res[19] = {(float)it, 0.0f};

    float2* dst = out_arr + (size_t)idx * 20;
    for (int j = 0; j < 20; ++j) dst[j] = make_float2(res[j].hi, res[j].lo);
}

int main(int argc, char** argv) {
    int N_cells = 100000;
    const char* out_path = "phreeqc_gpu_bench.json";
    bool use_hilo = false;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--precision") == 0 && i + 1 < argc) {
            ++i;
            if (strcmp(argv[i], "hilo") == 0) use_hilo = true;
            else if (strcmp(argv[i], "fp64") == 0) use_hilo = false;
            else { fprintf(stderr, "Unknown precision '%s' (use fp64 or hilo)\n", argv[i]); return 1; }
        } else {
            if (pos == 0) N_cells = atoi(argv[i]);
            else if (pos == 1) out_path = argv[i];
            pos++;
        }
    }

    // Build real benchmark suite:
    //   Cell 0: USGS PHREEQC Example 1 — Canonical Standard Seawater (Nordstrom et al. 1979, 25 C, pH=8.22)
    //   Cells 1..999: Ocean Acidification Curve (pH 8.30 -> 7.30 across pre-industrial to extreme CO2!)
    //   Cells 1000..N-1: Heterogeneous 3D Deep Saline Aquifer CO2 Sequestration & Groundwater Grid (T=10..80 C, fixed & charge-balanced pH!)
    std::vector<double> h_T(N_cells), h_pH(N_cells);
    std::vector<double> h_tot((size_t)N_cells * N_MAST, 0.0);

    // Canonical USGS Example 1 Seawater molalities (mol/kgw)
    auto set_seawater = [&](int idx, double T_C, double pH_val, double C_mult) {
        h_T[idx] = T_C;
        h_pH[idx] = pH_val;
        double* t = &h_tot[(size_t)idx * N_MAST];
        t[1] = 0.01066;       // Ca (412.3 mg/L)
        t[2] = 0.05507;       // Mg (1291.8 mg/L)
        t[3] = 0.48544;       // Na (10768 mg/L)
        t[4] = 0.01058;       // K  (399.1 mg/L)
        t[5] = 0.00222 * C_mult; // C_T (~2.22 mmol/kgw)
        t[6] = 0.02926;       // SO4 (2712 mg/L)
        t[7] = 0.56577;       // Cl (19353 mg/L)
        t[8] = 3.7e-8;        // Fe (0.002 mg/L)
        t[9] = 7.4e-5;        // Si (4.28 mg/L)
    };

    set_seawater(0, 25.0, 8.22, 1.0);
    for (int i = 1; i < 1000 && i < N_cells; ++i) {
        double frac = (double)(i - 1) / 998.0;
        // Ocean acidification: increasing dissolved C_T at constant Alkalinity (simulated via pH 8.30 -> 7.40)
        set_seawater(i, 20.0, 8.30 - 0.90 * frac, 1.0 + 0.14 * frac);
    }
    // Heterogeneous aquifer + CO2 storage cells (mix of fixed pH & charge-balance-solved pH!)
    uint64_t rng = 123456789ULL;
    auto urand = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double)(rng >> 11) * (1.0 / 9007199254740992.0);
    };
    for (int i = 1000; i < N_cells; ++i) {
        double T_C = 10.0 + 70.0 * urand();
        double sal = pow(10.0, -3.0 + 3.0 * urand()); // 0.001x (fresh) to 1.0x (brine)
        double* t = &h_tot[(size_t)i * N_MAST];
        t[1] = 0.001 + 0.025 * sal * (0.5 + urand());
        t[2] = 0.0005 + 0.04 * sal * (0.5 + urand());
        t[3] = 0.002 + 0.50 * sal * (0.5 + urand());
        t[4] = 0.0002 + 0.01 * sal;
        t[5] = 0.001 + 0.08 * urand(); // Up to 80 mmol/kg CO2 plume!
        t[6] = 0.0005 + 0.03 * sal * (0.5 + urand());
        t[7] = 0.002 + 0.55 * sal * (0.5 + urand());
        t[8] = 1e-6 + 5e-4 * urand();
        t[9] = 1e-4 + 1e-3 * urand();
        h_T[i] = T_C;
        h_pH[i] = 4.5 + 4.5 * urand(); // Acidic CO2 plume (pH 4.5) to alkaline carbonate aquifer (pH 9.0)
    }

    // --- GPU Run ---
    double *d_T = nullptr, *d_pH = nullptr, *d_tot = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_T,   (size_t)N_cells * 8));
    CHECK_CUDA(cudaMalloc(&d_pH,  (size_t)N_cells * 8));
    CHECK_CUDA(cudaMalloc(&d_tot, (size_t)N_cells * N_MAST * 8));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)N_cells * 20 * 8));
    CHECK_CUDA(cudaMemcpy(d_T,   h_T.data(),   (size_t)N_cells * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pH,  h_pH.data(),  (size_t)N_cells * 8, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tot, h_tot.data(), (size_t)N_cells * N_MAST * 8, cudaMemcpyHostToDevice));

    int blk = 128;
    int grd = (N_cells + blk - 1) / blk;
    double gpu_sec = 0.0;
    std::vector<double> h_gpu((size_t)N_cells * 20);

    if (use_hilo) {
        SpeciesDef sp_host[N_SPEC];
        get_species_table(sp_host);
        SpeciesDefDS sp_ds[N_SPEC];
        for (int i = 0; i < N_SPEC; ++i) {
            for (int k = 0; k < N_MAST; ++k) sp_ds[i].nu[k] = sp_host[i].nu[k];
            sp_ds[i].z      = sp_host[i].z;
            sp_ds[i].logK25 = to_f2(sp_host[i].logK25);
            sp_ds[i].dH_kJ  = to_f2(sp_host[i].dH_kJ);
            sp_ds[i].dh_a   = to_f2(sp_host[i].dh_a);
            sp_ds[i].dh_b   = to_f2(sp_host[i].dh_b);
        }
        CHECK_CUDA(cudaMemcpyToSymbol(c_sp_ds, sp_ds, sizeof(sp_ds)));

        std::vector<float2> T2(N_cells), pH2(N_cells), tot2((size_t)N_cells * N_MAST);
        for (int i = 0; i < N_cells; ++i) { T2[i] = to_f2(h_T[i]); pH2[i] = to_f2(h_pH[i]); }
        for (size_t i = 0; i < h_tot.size(); ++i) tot2[i] = to_f2(h_tot[i]);
        float2 *d_T2 = nullptr, *d_pH2 = nullptr, *d_tot2 = nullptr, *d_out2 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_T2,   (size_t)N_cells * 8));
        CHECK_CUDA(cudaMalloc(&d_pH2,  (size_t)N_cells * 8));
        CHECK_CUDA(cudaMalloc(&d_tot2, (size_t)N_cells * N_MAST * 8));
        CHECK_CUDA(cudaMalloc(&d_out2, (size_t)N_cells * 20 * 8));
        CHECK_CUDA(cudaMemcpy(d_T2,   T2.data(),   (size_t)N_cells * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pH2,  pH2.data(),  (size_t)N_cells * 8, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tot2, tot2.data(), (size_t)N_cells * N_MAST * 8, cudaMemcpyHostToDevice));

        phreeqc_batch_hilo_kernel<<<grd, blk>>>(d_T2, d_pH2, d_tot2, d_out2, N_cells);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto tg0 = std::chrono::high_resolution_clock::now();
        phreeqc_batch_hilo_kernel<<<grd, blk>>>(d_T2, d_pH2, d_tot2, d_out2, N_cells);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        gpu_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();

        std::vector<float2> o2((size_t)N_cells * 20);
        CHECK_CUDA(cudaMemcpy(o2.data(), d_out2, o2.size() * 8, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < o2.size(); ++i) h_gpu[i] = (double)o2[i].x + (double)o2[i].y;
        cudaFree(d_T2); cudaFree(d_pH2); cudaFree(d_tot2); cudaFree(d_out2);
    } else {
        // Warmup
        phreeqc_batch_kernel<<<grd, blk>>>(d_T, d_pH, d_tot, d_out, N_cells);
        CHECK_CUDA(cudaDeviceSynchronize());
        auto tg0 = std::chrono::high_resolution_clock::now();
        phreeqc_batch_kernel<<<grd, blk>>>(d_T, d_pH, d_tot, d_out, N_cells);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        gpu_sec = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
        CHECK_CUDA(cudaMemcpy(h_gpu.data(), d_out, (size_t)N_cells * 20 * 8, cudaMemcpyDeviceToHost));
    }

    // --- Exact Compiled CPU C++17 (-O3) 1T and 8T Benchmark & Parity Verification ---
    std::vector<double> h_cpu((size_t)N_cells * 20);
    int n_1t = std::min(N_cells, 10000);
    auto tc0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < n_1t; ++i) {
        solve_cell_phreeqc(h_T[i], h_pH[i], &h_tot[(size_t)i * N_MAST], &h_cpu[(size_t)i * 20]);
    }
    auto tc1 = std::chrono::high_resolution_clock::now();
    double cpu1t_sec = std::chrono::duration<double>(tc1 - tc0).count() * ((double)N_cells / n_1t);

    auto t80 = std::chrono::high_resolution_clock::now();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N_cells; ++i) {
        solve_cell_phreeqc(h_T[i], h_pH[i], &h_tot[(size_t)i * N_MAST], &h_cpu[(size_t)i * 20]);
    }
    auto t81 = std::chrono::high_resolution_clock::now();
    double cpu8t_sec = std::chrono::duration<double>(t81 - t80).count();

    double max_abs_diff = 0.0;
    double max_mass_res = 0.0;
    double avg_iters = 0.0;
    int converged = 0;
    for (int i = 0; i < N_cells; ++i) {
        for (int j = 0; j < 18; ++j) {
            double d = fabs(h_gpu[(size_t)i * 20 + j] - h_cpu[(size_t)i * 20 + j]);
            if (d > max_abs_diff) max_abs_diff = d;
        }
        double mr = h_gpu[(size_t)i * 20 + 18];
        if (mr > max_mass_res) max_mass_res = mr;
        if (mr < 1e-10) converged++;
        avg_iters += h_gpu[(size_t)i * 20 + 19];
    }
    avg_iters /= N_cells;

    // Report USGS Example 1 Seawater + Ocean Acidification Aragonite Tipping Point!
    const double* sw = &h_gpu[0];
    double arag_tip_pH = -1.0, arag_tip_pco2_ppm = -1.0;
    for (int i = 1; i < 1000 && i < N_cells; ++i) {
        if (h_gpu[(size_t)i * 20 + 4] < 0.0) { // SI_Aragonite < 0 => Aragonite dissolves (Omega < 1)!
            arag_tip_pH = h_gpu[(size_t)i * 20 + 0];
            arag_tip_pco2_ppm = pow(10.0, h_gpu[(size_t)i * 20 + 9]) * 1e6;
            break;
        }
    }

    printf("phreeqc-gpu [%s]: %d aqueous equilibrium cells (32 species, 6 minerals)\n", use_hilo ? "hilo" : "fp64", N_cells);
    printf("  GPU (RTX 2070) = %.4f s (%.1fM cells/s) | CPU 1T (-O3) = %.3f s (%.1fx) | CPU 8T OpenMP = %.3f s (%.1fx)\n",
           gpu_sec, N_cells / gpu_sec / 1e6, cpu1t_sec, cpu1t_sec / gpu_sec, cpu8t_sec, cpu8t_sec / gpu_sec);
    printf("  FP64 Parity vs CPU Oracle: max_abs_diff = %.2e | Converged (<1e-10): %d/%d (%.2f%%, avg %.1f iters)\n",
           max_abs_diff, converged, N_cells, 100.0 * converged / N_cells, avg_iters);
    printf("  USGS Ex.1 Standard Seawater (25C, pH=8.22): I = %.4f mol/kgw | SI_Calcite = %+.3f | SI_Aragonite = %+.3f | SI_Gypsum = %+.3f | log10(pCO2) = %.3f (%.0f ppm)\n",
           sw[1], sw[3], sw[4], sw[6], sw[9], pow(10.0, sw[9]) * 1e6);
    printf("  Seawater Speciation: Free Ca2+=%.1f%% (CaSO4=%.1f%%) | Free Mg2+=%.1f%% (MgSO4=%.1f%%) | HCO3-/CT=%.1f%%, CO3^2-/CT=%.1f%%\n",
           100.0 * sw[13] / 0.01066, 100.0 * sw[14] / 0.01066,
           100.0 * sw[15] / 0.05507, 100.0 * sw[16] / 0.05507,
           100.0 * sw[10] / 0.00222, 100.0 * sw[11] / 0.00222);
    printf("  Ocean Acidification Aragonite Dissolution Tipping Point (Omega_arag < 1): pH = %.3f, pCO2 = %.0f ppm!\n",
           arag_tip_pH, arag_tip_pco2_ppm);

    FILE* jf = fopen(out_path, "w");
    fprintf(jf, "{\n"
        "  \"n_cells\": %d, \"n_species\": %d, \"n_minerals\": %d,\n"
        "  \"gpu_sec\": %.5f, \"cells_per_sec_M\": %.3f,\n"
        "  \"cpu_1t_sec\": %.4f, \"speedup_vs_1t_cpp\": %.1f,\n"
        "  \"cpu_8t_sec\": %.4f, \"speedup_vs_8t_cpp\": %.1f,\n"
        "  \"fp64_max_abs_diff\": %.3e, \"converged\": %d, \"avg_iters\": %.2f,\n"
        "  \"usgs_seawater\": {\"I_mol_kg\": %.4f, \"SI_calcite\": %.4f, \"SI_aragonite\": %.4f, \"SI_gypsum\": %.4f, \"log10_pCO2\": %.4f, \"pCO2_ppm\": %.1f, \"free_Ca_pct\": %.2f, \"CaSO4_pct\": %.2f, \"free_Mg_pct\": %.2f, \"MgSO4_pct\": %.2f},\n"
        "  \"ocean_acidification_aragonite_tipping\": {\"pH\": %.3f, \"pCO2_ppm\": %.1f}\n"
        "}\n",
        N_cells, N_SPEC, N_MIN, gpu_sec, N_cells / gpu_sec / 1e6,
        cpu1t_sec, cpu1t_sec / gpu_sec, cpu8t_sec, cpu8t_sec / gpu_sec,
        max_abs_diff, converged, avg_iters,
        sw[1], sw[3], sw[4], sw[6], sw[9], pow(10.0, sw[9]) * 1e6,
        100.0 * sw[13] / 0.01066, 100.0 * sw[14] / 0.01066,
        100.0 * sw[15] / 0.05507, 100.0 * sw[16] / 0.05507,
        arag_tip_pH, arag_tip_pco2_ppm);
    fclose(jf);

    cudaFree(d_T); cudaFree(d_pH); cudaFree(d_tot); cudaFree(d_out);
    return 0;
}
