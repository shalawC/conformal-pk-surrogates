"""All numerical constants of the project, each with its source.

Three kinds of values appear here and they are labelled explicitly:

  [T09]    read from Thomson AH, Staatz CE, Tobin CM, Gall M, Lovering AM.
           "Development and evaluation of vancomycin dosage guidelines designed to
           achieve new target concentrations." J Antimicrob Chemother 2009;63(5):1050-7.
           doi:10.1093/jac/dkp085. Values were read from the accepted author manuscript
           (strathprints.strath.ac.uk/13001), Tables 1, 2, 4, 5 and the Methods text.
  [CG76]   Cockcroft DW, Gault H. "Prediction of creatinine clearance from serum
           creatinine." Nephron 1976;16:31-41 (reference 24 of [T09]).
  [LABEL]  Vancomycin hydrochloride for injection, prescribing information (Pfizer):
           "administered at no more than 10 mg/min or over a period of at least
           60 minutes, whichever is longer".
  [DESIGN] a choice made for this study. NOT taken from the literature. These are
           the knobs of the synthetic experiment and are reported as such in the paper.
"""
from __future__ import annotations

# --------------------------------------------------------------------------------------
# Population PK model: two-compartment, IV infusion                     [T09] Table 2
# --------------------------------------------------------------------------------------
CL_TYPICAL_L_H = 2.99        # typical CL (L/h) at CLcr = 66 mL/min
CL_CRCL_SLOPE = 0.0154       # proportional change in CL per mL/min of CLcr away from 66
CL_CRCL_REF = 66.0           # reference CLcr (mL/min)
V1_L_PER_KG = 0.675          # central volume (L/kg total body weight)
V2_L_PER_KG = 0.732          # peripheral volume (L/kg total body weight)
Q_L_H = 2.28                 # inter-compartmental clearance. Table 2 prints the unit as
                             # "h-1"; the key calls it "intercompartmental CL", so we
                             # read it as L/h.
# Inter-individual variability, reported as CV% of a log-normal ("log-linear") model.
# We use omega = CV/100 as the SD of the normal random effect on the log scale.
OMEGA_CL = 0.27
OMEGA_V1 = 0.15
OMEGA_V2 = 1.30
OMEGA_Q = 0.49
# Residual error of [T09] (additive 1.6 mg/L, proportional 15%) is deliberately NOT
# used: the label in this project is the simulator output, not an assay measurement.

# [DESIGN] random effects are truncated to +/- ETA_TRUNC_SD standard deviations to avoid
# non-physiological parameter values (omega_V2 = 1.30 is very wide; [T09] itself reports
# non-physiological individual estimates when all parameters were freed).
ETA_TRUNC_SD = 2.5

# --------------------------------------------------------------------------------------
# Demographics                                                           [T09] Table 1
# --------------------------------------------------------------------------------------
# [T09] reports only median (range) for the model-building data set (n = 398):
AGE_MEDIAN, AGE_MIN, AGE_MAX = 66.0, 16.0, 97.0            # years
WEIGHT_MEDIAN, WEIGHT_MIN, WEIGHT_MAX = 72.0, 40.0, 159.0  # kg (total body weight)
SECR_MIN, SECR_MAX = 30.0, 573.0                           # umol/L, observed range
SECR_T09_MEDIAN = 98.0                                     # umol/L (for reference only)
PROB_MALE = 0.63
SECR_FLOOR = 60.0   # [T09] Methods: SeCr below 60 umol/L is set to 60 umol/L for CLcr

# [DESIGN] distribution shapes; [T09] does not report them. Spreads are chosen so that
# the published range is roughly +/- 3 SD around the published median.
AGE_SD = 16.0              # truncated normal on [AGE_MIN, AGE_MAX]
WEIGHT_SD_LOG = 0.22       # truncated log-normal on [WEIGHT_MIN, WEIGHT_MAX]
SECR_SD_LOG = 0.40         # truncated log-normal on [SECR_MIN, SECR_MAX]

# --------------------------------------------------------------------------------------
# Source / target populations                                                 [DESIGN]
# --------------------------------------------------------------------------------------
# Shift severity s in [0, 1]. s = 0 is the source population ("normal renal function"):
# serum creatinine centred at 80 umol/L, inside the usual adult reference range
# (60 umol/L is the lower reference limit quoted in [T09]). The target population at
# severity s has
#     median SeCr = SECR_SOURCE_MEDIAN * SECR_SHIFT_RATIO ** s
#     mean age    = AGE_MEDIAN + AGE_SHIFT_YEARS * s
# Everything else (sex, weight, random effects, dosing rule, simulator) is identical, so
# the shift is a pure covariate shift and the density ratio is known in closed form.
SECR_SOURCE_MEDIAN = 80.0
SECR_SHIFT_RATIO = 2.0
AGE_SHIFT_YEARS = 8.0
SEVERITIES = (0.0, 0.25, 0.5, 0.75, 1.0)

# --------------------------------------------------------------------------------------
# Renal function                                                                [CG76]
# --------------------------------------------------------------------------------------
# CLcr (mL/min) = (140 - age) * weight / (72 * SCr[mg/dL]), times 0.85 for women,
# with total body weight as in the final model of [T09].
UMOL_PER_MGDL_CREATININE = 88.4   # unit conversion (creatinine molar mass 113.12 g/mol)
CG_FEMALE_FACTOR = 0.85

# --------------------------------------------------------------------------------------
# Dosing                                                       [T09] Tables 4 and 5
# --------------------------------------------------------------------------------------
# Loading dose by weight: <60 kg 1000 mg, 60-90 kg 1500 mg, >90 kg 2000 mg.
LOADING_WEIGHT_EDGES = (60.0, 90.0)
LOADING_DOSES_MG = (1000.0, 1500.0, 2000.0)
# Maintenance dose by CLcr (mL/min):
#   <20: 500 mg q48h | 20-29: 500 q24h | 30-39: 750 q24h | 40-54: 500 q12h
#   55-74: 750 q12h  | 75-89: 1000 q12h | 90-110: 1250 q12h | >110: 1500 q12h
MAINT_CRCL_EDGES = (20.0, 30.0, 40.0, 55.0, 75.0, 90.0, 110.0)
MAINT_DOSES_MG = (500.0, 500.0, 750.0, 500.0, 750.0, 1000.0, 1250.0, 1500.0)
MAINT_INTERVALS_H = (48.0, 24.0, 24.0, 12.0, 12.0, 12.0, 12.0, 12.0)
DOSE_STEP_MG = 250.0   # [T09] Methods: doses are multiples of 250 mg

# [DESIGN] prescriber deviation from the guideline: the maintenance dose is moved by
# -250 / 0 / +250 mg with these probabilities (never below 250 mg). This makes dose a
# genuine input rather than a deterministic function of weight and CLcr.
DOSE_DEVIATION_STEPS = (-1, 0, 1)
DOSE_DEVIATION_PROBS = (0.2, 0.6, 0.2)

# [DESIGN] the first maintenance dose is given one dosing interval after the loading dose.
# Infusion duration                                                             [LABEL]
MAX_INFUSION_RATE_MG_PER_MIN = 10.0
MIN_INFUSION_DURATION_H = 1.0

# --------------------------------------------------------------------------------------
# Simulation horizon and outputs
# --------------------------------------------------------------------------------------
# [T09] evaluates guidelines on "the first 4 days of therapy"; 96 h is a pre-dose time
# for every interval in Table 5 (12, 24, 48 h).
T_END_H = 96.0
AUC_WINDOW_H = 24.0       # AUC over the last 24 h, as in the AUC24/MIC criterion of [T09]
# Therapeutic window for the trough (mg/L): the target of the [T09] guidelines.
TROUGH_WINDOW_MG_L = (10.0, 15.0)
TROUGH_WINDOW_WIDE_MG_L = (10.0, 20.0)   # secondary range also reported in [T09]

# --------------------------------------------------------------------------------------
# Numerical settings for the ODE simulator                                    [DESIGN]
# --------------------------------------------------------------------------------------
ODE_METHOD = "LSODA"
ODE_RTOL = 1e-8
ODE_ATOL = 1e-10

# --------------------------------------------------------------------------------------
# Data set sizes and seeds                                                    [DESIGN]
# --------------------------------------------------------------------------------------
N_TRAIN = 10_000          # source; surrogate training (and model selection)
N_CALTEST_SOURCE = 20_000  # source; re-split 100x into calibration / unshifted test
N_TEST_SHIFTED = 20_000    # per severity > 0; shifted test pool (5,000 drawn per resplit)
N_UNLABELED = 20_000       # per population; covariates only, for density-ratio fitting
MASTER_SEED = 20261113
