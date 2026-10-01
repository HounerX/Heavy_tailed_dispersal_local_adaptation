

## Compiling and running the cline simulator

### Requirements

The simulator requires a C++ compiler and the Eigen library. Eigen is already included in the GitHub folder; make sure it is in the same directory as the C++ code when compiling. It is a header-only library.

On Linux:

```bash
sudo apt update
sudo apt install g++ libeigen3-dev libcairo2
```

Compile the program with:

```bash
g++ -O3 -std=c++17 -I Eigen/ clinesim_v7.cpp -o clinesim_v7
```
### R requirements

Install R, then run the following command in R to install the packages used by the analysis and plotting scripts:

```r
install.packages(c(
  "ggplot2", "dplyr", "tidyr", "patchwork", "Matrix",
  "scales", "readr", "tibble", "binom"
))
```

Some scripts save figures using `cairo_pdf()`. Check support with:

```r
capabilities("cairo")
```

If this returns `FALSE`, your installation of R lacks working Cairo support. On a Mac, install [XQuartz](https://www.xquartz.org/),  then restart your computer  and install again
```r
install.packages("Cairo")
```

### Basic usage

```bash
./clinesim MODE [OPTIONS]
```

`MODE` is required and must be the first argument. It determines the spatial selection landscape.

### Selection-mode overview

The first argument after `./clinesim` specifies how selection changes across space.

| Mode | Description |
|---|---|
| `patch` | Selection is constant and positive inside the central patch and constant and negative outside it. The patch extends from $-b$ to $+b$. |
| `vshape` | Selection is strongest at the center, decreases linearly with distance, and crosses zero at $\lvert x\rvert=b$. |
| `smoothpatch` | Selection is strongest at the center and changes smoothly toward the outside value. Here, `b` controls the width of the selected region. |
| `standard` | The habitat contains two environments: selection is $s_1$ on the left and $s_2$ on the right. |
| `sigmoid` | A smooth central patch. Selection is approximately $s_1$ near the center, crosses zero at $\lvert x\rvert=b$, and approaches $s_2$ outside the patch. |

For `patch`, `vshape`, `smoothpatch`, and `sigmoid`, the patch allele begins at frequency 1 inside $\lvert x\rvert\le b$ and 0 outside. For `standard`, it begins at frequency 0 on the left and 1 on the right.

### Detailed selection modes

The first argument after `./clinesim` specifies how selection changes across space.

| Mode | Description |
|---|---|
| `patch` | Selection is exactly $s_1$ inside the central patch, where $\lvert x\rvert\le b$, and exactly $s_2$ outside it. This produces an abrupt change in selection at each patch boundary. |
| `vshape` | Selection begins at $s_1$ at the center and decreases linearly with distance according to $s(x)=s_1(1-\lvert x\rvert/b)$. Its slope with respect to distance is therefore $-s_1/b$, and it crosses zero at $\lvert x\rvert=b$. The `-slope` option does not affect this mode. The linear function is prevented from decreasing indefinitely by clipping it at $s_2$: $s(x)=\max\{s_2,\ s_1(1-\lvert x\rvert/b)\}$. It first reaches $s_2$ at $\lvert x\rvert=b(1-s_2/s_1)$ and then remains exactly equal to $s_2$. When $s_2=-s_1$, this outer plateau begins at $\lvert x\rvert=2b$. |
| `smoothpatch` | Selection is exactly $s_1$ at the center and changes smoothly toward $s_2$ with increasing distance: $s(x)=s_2+(s_1-s_2)\exp[-x^2/(2b^2)]$. Here, `b` controls the width of the central selected region. Selection approaches $s_2$ asymptotically rather than reaching a clipped plateau at a specific distance. |
| `standard` | The habitat contains two environments separated at $x=0$. Selection is exactly $s_1$ for $x\le0$ and exactly $s_2$ for $x>0$. |
| `sigmoid` | Selection changes smoothly from approximately $s_1$ near the center to $s_2$ far outside the patch. It crosses exactly through zero at $\lvert x\rvert=b$. The `-slope` option specifies the magnitude of the slope at this zero crossing, so the slope there is $-\lvert\text{slope}\rvert$. Increasing `-slope` makes the transition sharper, whereas decreasing it makes the transition more gradual. Unlike `vshape`, the sigmoid is not clipped at a finite distance: it approaches $s_2$ asymptotically and never decreases below $s_2$. |

For `patch`, `vshape`, `smoothpatch`, and `sigmoid`, the patch allele begins at frequency 1 inside $\lvert x\rvert\le b$ and 0 outside. For `standard`, it begins at frequency 0 on the left and 1 on the right.

For `vshape`, the magnitude of the linear-decay slope is $s_1/b$.

For `sigmoid`, the `-slope` flag can take any slope value independently of the crossover point $b$.

### Dispersal kernels

- `dexp` is a generalized-normal or double-exponential kernel. `c=2` gives a Gaussian kernel, `c=1` gives a Laplace kernel, and values below 2 produce heavier tails.

- `dweibull` is a symmetric two-tailed Weibull kernel.

The kernels are standardized to have variance one in the simulator.

The simulator uses reflecting boundaries at $-H$ and $H$.

### Example

Run an asymmetric sigmoid landscape with dominant inheritance, habitat boundaries from $-250$ to $250$, and a slope of 0.019 at the zero crossing $\lvert x\rvert=b$ until equilibrium. The code automatically calculates the equivalent $k$ parameter for the sigmoid function to achieve this, as outlined in the paper:

```bash
mkdir -p results

./clinesim sigmoid \
  -k dexp \
  -c 0.2 \
  -H 250 \
  -asym \
  -s1 0.246 \
  -s2 -0.372 \
  -slope 0.019 \
  -b 135 \
  -dominant \
  -Ne -1 \
  -gens auto \
  -o results/bishop_sigmoid_dominant
```

### Output

The simulator writes the final allele-frequency cline to a CSV file containing:

```text
x,allele_frequency
```

The selection coefficients are automatically appended to the input filename, as in `_s1_0.025_s2_-0.025_cline.csv`.

## Directory guide and reproducing the results of the paper

### Simulation and simulated-inference figure reproduction guide

The `sims` folder contains all the simulations used in the paper.

Each folder contains a specific scenario that we simulated. You can run all the simulations automatically by running the Bash script in each folder. This script first compiles the simulator and then loops through all the parameter combinations to reproduce the simulator's numerical cline solutions.

Each R script contains an efficient numerical solver for our SSS model, implemented as described in the Materials and Methods section of the paper.

#### Figures 2 and A.2

Run `plotting_mainfigure_SSS_2rows_logscale_noinv.R` in the `Numerical_solver_SSS_and_plotting_R` folder.

**For Figure 2, set:**

```r
# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.050_s2_-0.050_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- FALSE
```





**For Figure A.2, set:**

```r
# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.100_s2_-0.100_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- TRUE
```

#### Figures 3, A.3, A.4, A.5, and A.6

Run `SSS_multirespone_mainfigure.R` in the `Numerical_solver_SSS_and_plotting_R` folder.

**To produce Figure 3, set:**

```r
file_sims <- "../sims/additive_step/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"
KERNEL <- "dexp"
DOMINANCE_MODE <- "additive"

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.20","c0.30")

s1 <- 0.05
s2 <- 0.05
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "hard_donor"
```

**To produce Figure A.3, set:**

```r
file_sims <- "../sims/additive_step/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"
KERNEL <- "dweibull"
DOMINANCE_MODE <- "additive"

fatness_vals  <- c(0.35)
fatness_codes <- c("c0.35")
s1 <- 0.05
s2 <- 0.05
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "hard_donor"
```

**To produce Figure A.4, set:**

```r
file_sims <- "../sims/dominant_step/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"
KERNEL <- "dexp"
DOMINANCE_MODE <- "dominant"

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.2","c0.3")
s1 <- 0.05
s2 <- 0.05
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "hard_donor"
```

**To produce Figure A.5, set:**

```r
file_sims <- "../sims/dominant_sigmoid/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "sigmoid"
KERNEL <- "dexp"
DOMINANCE_MODE <- "dominant"

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.20","c0.30")

s1 <- 0.1
s2 <- 0.1
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "local_cline"
```

The steepness parameter is $k=0.38$ in the script, matching the empirically measured slope of 0.019 for the moth cline for s=0.1, as outlined in the paper. This k value is dependent on s1 and s2 (so it will be different when fitting the moth data). Please refer to Material and Methods for details 

**To produce Figure A.6, set:**

```r
file_sims <- "../sims/dominant_step/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"
KERNEL <- "dexp"
DOMINANCE_MODE <- "dominant"

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.2","c0.3")

s1 <- 0.05
s2 <- 0.05
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "local_cline"
```

#### Figure A.7

Run the script `nagyalki_negm_patch_analytic_approximation.R` in the `analytic_solver_and_plotter` folder.

This script contains the analytical solution described in the appendix for the tail of the cline under heavy-tailed dispersal.

#### Figure A.8

Run the script `Drift_vs_equilbriumclineplotter.R` in the `Drift_analysis` folder.

#### Figures A.9 and A.10

Run the script `plot_simulated_inference_figures.R` in the `inference_sims` folder.

## Peppered moth empirical inference of the historical cline

We included all the data reported in Saccheri et al. (2008).

The latitude and longitude data for both the classical 1970s dataset and the 2002 dataset are hard-coded in the script. They were obtained from the supplement to Saccheri et al. (2008).

In that script, we also use the same projection outlined in their methods to obtain a one-dimensional cline.

### Compiling and projecting the moth dataset

If you run `plot_pnas_cline_and_output.R` in the `moth_data_inference` folder, two files containing the one-dimensional clines will be generated: `carbonaria_early_table.csv` and `carbonaria_recent_table.csv`.


### Fitting and plotting Figures 5 and A.14

**For Figure 5:**

This uses the sigmoidal landscape described in the paper. Set:

```python
SELECTION_MODEL = "bishop_linear"
```

Then run `infer_moth_v7.py`. The output will be the fitted cline, including the data points, coordinates, and selection coefficient at each coordinate. The file containing this output is named:

```text
carbonaria_early_bishop_linear_sin0.246_sout0.372.csv
```

The fitting parameters and details are printed to the console and saved in:

```text
carbonaria_early_fit_summary_bishop_linear.csv
```

Then run `plot_lollipop_noinversion.R` with:

```r
INPUT_FILE <- "./carbonaria_early_bishop_linear_sin0.246_sout0.372.csv"
OUTPUT_PDF <- "../Figures/moth_cline_sigmoid_best.pdf"

# --- PATCH BOUNDARY (b) ---
PATCH_B_VAL <- 134.7 # This is the fitted value; it is entered manually.
```

**For Figure A.14:**

This is the same plot but with Wilson binomial confidence intervals for the data. Run `plot_lollipop_wilson.R` with the same configuration as before.

### Fitting and plotting Figure A.13

This uses the step landscape described in the paper. Set:

```python
SELECTION_MODEL = "asym_step"
```

Then run `infer_moth_v7.py`. As before, run `plot_lollipop_noinversion.R` to make the figure, using:

```r
INPUT_FILE <- "./carbonaria_early_asym_step_sin0.246_sout0.372.csv"
OUTPUT_PDF <- "../Figures/moth_cline_asym_best.pdf"

# --- PATCH BOUNDARY (b) ---
PATCH_B_VAL <- 137.1 # This is the fitted value; it is entered manually.
```

## Peppered moth temporal inference of the historical cline

Go to the folder named `Temporal analysis`.

### Figure A.11

This figure initializes the 1970s cline by fitting a three-piece Bézier curve, as in Saccheri et al. (2008). To generate the temporal fitting shown in the paper, run `moth_temporal_final.py` with:

```python
DATA_FILE = "carbonaria_early_table.csv"
RECENT_DATA_FILE = "carbonaria_recent_table.csv"
TEMPORAL_CLINES_FILE = "temporal_cline_predictions_bezier.csv"
# Temporal analysis: 30 generations from the historical cline to the recent cline.
TEMPORAL_GENERATIONS = 30

USE_THREE_BEZIER_INITIAL_CONDITION = True
# True  -> 3 connected cubic Bezier sections describe the historical cline;
#          compare Bezier->heavy vs Bezier->diffusion with an LRT.
# False -> fit historical heavy and diffusion equilibria; compare H/H, H/D, D/D by AIC.
```

The code will fit the Bézier curve and then simulate for 30 generations, as described in the papers. The likelihood is calculated based on the recent data in `carbonaria_recent_table.csv`. The fitted parameters and likelihoods will be printed to the console.

After that, you can run `plot_temporal_final_cline.R` with:

```r
INPUT_FILE <- "./temporal_cline_predictions_bezier.csv"
OUTPUT_PDF <- "./temporal_cline_fit_bezier.pdf"
```

### Figure A.12

As before, this time we start by fitting the SSS equilibrium model to the historical cline, as in Figure 5, using the sigmoidal landscape and then taking the heavy-tailed maximum-likelihood fit as the initial point. Run `moth_temporal_final.py` with:

```python
# ============================================
DATA_FILE = "carbonaria_early_table.csv"
RECENT_DATA_FILE = "carbonaria_recent_table.csv"
TEMPORAL_CLINES_FILE = "temporal_cline_predictions_sigmoidal.csv"
# Temporal analysis: 30 generations from the historical cline to the recent cline.
TEMPORAL_GENERATIONS = 30

USE_THREE_BEZIER_INITIAL_CONDITION = False
# True  -> 3 connected cubic Bezier sections describe the historical cline;
#          compare Bezier->heavy vs Bezier->diffusion with an LRT.
# False -> fit historical heavy and diffusion equilibria; compare H/H, H/D, D/D by AIC.
```

After that, you can run `plot_temporal_final_cline.R` with:

```r
INPUT_FILE <- "./temporal_cline_predictions_sigmoidal.csv"
OUTPUT_PDF <- "./temporal_cline_fit_sigmoidal.pdf"
```

## MRR experiment simulation
Go to the folder `MRR_experiment`

### Figure A.16

Run `bishop_mrr_simulation_fixed_empirical_SSS_labels.R` to reproduce the figure; refer to the main text for details.

### Figure A.17

In this analysis, we simulate the MRR experiments using data collected by Bishop (1972); refer to the paper for more details. In the `moth_data_and_inference` folder, run `bishop_empirical_equilibrium_cline_maker.R` to generate the equilibrium cline using Bishop's measured empirical moth dispersal distribution, under the same selection landscape used in Figure 5 and with the same sampling scheme (spacing and sample sizes) as the original cline.

Then run `infer_moth_v7.py` in the same folder; it is already configured with the filenames for the simulated cline. This will output the fitted cline as `bishop_simulated_cline_bishop_linear_sin0.246_sout0.372.csv`, with the fitting parameters printed to the console and saved in the `_summary` file. Finally, to reproduce Figure A.17, run `plot_lollipop_noinversion.R`.




# Fourier spectral solver and Figure

**Producing Figure 4**

To numerically solve the IDE in Fourier space and plot Figure 4 , run “fourier_numerical_simulation2.R” in the fourier_analysis folder
