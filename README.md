
## Compiling and running the cline simulator

  

### Requirements

  

The simulator requires a C++ compiler and the Eigen library (It is already included int he github folder make sure it is in the directory of the c++ code with compilin;it is a header only library).

  

On Linux:

  

```bash

sudo apt update

sudo apt install g++ libeigen3-dev

```

  

Compile the program with:

  

```bash

g++ -O3 -std=c++17 -I Eigen/ clinesim_v7.cpp -o clinesim_v7

```

  
  
  

### Basic usage

  

```bash

./clinesim MODE [OPTIONS]

```

  

`MODE` is required and must be the first argument. It determines the spatial selection landscape.

  
### Selection modes

The first argument after `./clinesim` specifies how selection changes across space.

| Mode | Description |
|---|---|
| `patch` | Selection is constant and positive inside the central patch and constant and negative outside it. The patch extends from $-b$ to $+b$. |
| `vshape` | Selection is strongest at the center, decreases linearly with distance, and crosses zero at $\lvert x\rvert=b$. |
| `smoothpatch` | Selection is strongest at the center and changes smoothly toward the outside value. Here, `b` controls the width of the selected region. |
| `standard` | The habitat contains two environments: selection is $s_1$ on the left and $s_2$ on the right. |
| `sigmoid` | A smooth central patch. Selection is approximately $s_1$ near the center, crosses zero at $\lvert x\rvert=b$, and approaches $s_2$ outside the patch. |

For `patch`, `vshape`, `smoothpatch`, and `sigmoid`, the patch allele begins at frequency 1 inside $\lvert x\rvert\le b$ and 0 outside. For `standard`, it begins at frequency 0 on the left and 1 on the right.

### Command-line options

| Option | Default | Description |
|---|---:|---|
| `-k STRING` | `dexp` | Dispersal kernel. Accepted values are `dexp`, `dweibull`, and `mixnorm`. |
| `-c FLOAT` | `2.0` | Kernel-shape parameter. For `dexp` and `dweibull`, it controls the distributional shape. For `mixnorm`, it specifies the kurtosis. |
| `-H INT` | `250` | Habitat half-length. The spatial domain is $[-H,H]$. |
| `-s FLOAT` | `0.025` | Symmetric selection magnitude. Without `-asym`, the program sets $s_1=+s$ and $s_2=-s$. |
| `-asym` | off | Allows separate selection coefficients to be specified with `-s1` and `-s2`. |
| `-s1 FLOAT` | — | Selection inside or at the center of the patch. In `standard` mode, this is selection on the left. Normally positive. Requires `-asym`. |
| `-s2 FLOAT` | — | Selection outside the patch. In `standard` mode, this is selection on the right. Normally negative. Requires `-asym`. |
| `-slope FLOAT` | `0.019` | For `sigmoid` mode only, the absolute slope where selection crosses zero at $\lvert x\rvert=b$. |
| `-dominant` | off | Uses the dominant-allele update $p'=p+s(x)p(1-p)^2$. Without this flag, the additive update $p'=p+s(x)p(1-p)$ is used. |
| `-Ne INT` | `10000` | Effective population size used for Wright–Fisher drift. Use `-Ne -1` for a deterministic simulation without drift. |
| `-b INT` | `10` | Controls the patch width. It is the patch boundary in `patch`, the zero crossing in `vshape` and `sigmoid`, and the width parameter in `smoothpatch`. It is not used in `standard` mode. |
| `-gens INT` | `10000` | Number of generations to simulate. |
| `-gens auto` | — | Runs until the largest allele-frequency change between consecutive generations is at most $10^{-9}$. This is best used with `-Ne -1`. |
| `-o STRING` | `output` | Output filename prefix. Do not include the automatically generated selection-coefficient suffix or `.csv` extension. |
| `-seed INT` | `88` | Random-number seed for genetic drift. It has no effect when `-Ne -1` is used. |

If `-asym` is supplied, both `-s1` and `-s2` must also be supplied. Any value supplied with `-s` is then ignored.

If `-asym` is not supplied, values given with `-s1` or `-s2` are ignored. The program instead uses $s_1=+s$ and $s_2=-s$, with $s=0.025$ by default.

  

### Dispersal kernels

  

* `dexp` is a generalized-normal or double-exponential kernel. `c=2` gives a Gaussian kernel, `c=1` gives a Laplace kernel, and values below 2 produce heavier tails.

* `dweibull` is a symmetric two-tailed Weibull kernel.

  
  
  

The kernels are standardized to have variance one in the simulator.

  

The simulator uses reflecting boundaries at \(-H\) and \(H\).

  

### Example

  
  

Run an asymmetric sigmoid landscape with dominant inheritance with habitat boundary -250 to 250 until equilibrium with slope of 0.019 at x=0 (the code automatically calculate the equivelent k parameter for the sigmoid function to achieve that as outlined in the paper):

  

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

with the selection coefficients automatically appened to the file name inputed such as _s1_0.025_s2_-0.025_cline.csv

  
  
Directory guide and reproducing the results of the paper
## Simulation and simulated inference  Figure reproduction guide
  

sims folder contain all the simulations used in the paper

  

Each folder has a specific scenario we simulated and you can run all the simulations automatically by just running the bash script in each folder. This script will first compile the simulator and then loop through all the parameter combinations to reproduce the numerical solutions for the cline/simulator

  
  
  
  
  

For the R scripts, you will find each script contain a efficient numerical solver for our SSS model with the implementaiton described in the material and methods of the paper.

  

## **For Figures: 2, A2**

 You can run plotting_mainfigure_SSS_2rows_logscale_noinv.R in the "Numerical_solver_SSS_and_plotting_R" folder


For figure 2:

set

```

# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.050_s2_-0.050_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- FALSE 

```




For figure A2:
set 
```
# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.100_s2_-0.100_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- TRUE 
```


## **For Figure 3, A3, A4, A5, A6**

You can run SSS_multirespone_mainfigure.R in the “Numerical_solver_SSS_and_plotting_R” folder

** To produce Figure 3**
set
```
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


** To produce Figure A.3**

set

```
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



** To produce Figure A.4**


set

```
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

** To produce Figure A.5**
set
```
file_sims <- "../sims/dominant_sigmoid/"

SOLVER_TYPE <- "sss_approx"

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "sigmoid"
KERNEL <- "dexp"
DOMINANCE_MODE <- "dominant"


fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.2","c0.3")


s1 <- 0.1
s2 <- 0.1
# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor" uses the 1/0 approximation shown in the paper, "local_cline" uses the q(x) coupled system shown in the paper
STEP_DONOR_MODE <- "local_cline"

```
The steepness parameter k=0.39 to match the 0.019 slope that was emperically measured for the moth cline  as outlined in the paper

** To produce Figure A.6**


```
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


## **For Figure A.7**

Run the script "nagyalki_negm_patch_analytic_approximation.R" in folder "analytic_solver_and_plotter"



## **For Figure A.8**

Run the script Drift_vs_equilbriumclineplotter.R in folder "Drift_analysis"

## **For Figure A.9 and A.10**

Run the script "plot_simulated_inference_figures.R" in folder "inference_sims"



# Peperred moth MRR sims and emperical inference 
