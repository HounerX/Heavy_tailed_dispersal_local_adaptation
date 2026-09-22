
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


### Selection modes

The first argument after `./clinesim` specifies how selection changes across space.

| Mode | Description |
|---|---|
| `patch` | Selection is exactly $s_1$ inside the central patch, where $\lvert x\rvert\le b$, and exactly $s_2$ outside it. This produces an abrupt change in selection at each patch boundary. |
| `vshape` | Selection begins at $s_1$ at the center and decreases linearly with distance according to $s(x)=s_1(1-\lvert x\rvert/b)$. Its slope with respect to distance is therefore $-s_1/b$, and it crosses zero at $\lvert x\rvert=b$. The `-slope` option does not affect this mode. The linear function is prevented from decreasing indefinitely by clipping it at $s_2$: $s(x)=\max\{s_2,\ s_1(1-\lvert x\rvert/b)\}$. It first reaches $s_2$ at $\lvert x\rvert=b(1-s_2/s_1)$ and then remains exactly equal to $s_2$. When $s_2=-s_1$, this outer plateau begins at $\lvert x\rvert=2b$. |
| `smoothpatch` | Selection is exactly $s_1$ at the center and changes smoothly toward $s_2$ with increasing distance: $s(x)=s_2+(s_1-s_2)\exp[-x^2/(2b^2)]$. Here, `b` controls the width of the central selected region. Selection approaches $s_2$ asymptotically rather than reaching a clipped plateau at a specific distance. |
| `standard` | The habitat contains two environments separated at $x=0$. Selection is exactly $s_1$ for $x\le0$ and exactly $s_2$ for $x>0$. |
| `sigmoid` | Selection changes smoothly from approximately $s_1$ near the center to $s_2$ far outside the patch. It crosses exactly through zero at $\lvert x\rvert=b$. The `-slope` option specifies the magnitude of the slope at this zero crossing, so the slope there is $-\lvert\text{slope}\rvert$. Increasing `-slope` makes the transition sharper, whereas decreasing it makes the transition more gradual. Unlike `vshape`, the sigmoid is not clipped at a finite distance: it approaches $s_2$ asymptotically and never decreases below $s_2$. |

For `patch`, `vshape`, `smoothpatch`, and `sigmoid`, the patch allele begins at frequency 1 inside $\lvert x\rvert\le b$ and 0 outside. For `standard`, it begins at frequency 0 on the left and 1 on the right.

For `vshape`, the slope of the linear decay is chosen by setting it to $\frac{s_1}{b}.$

For `sigmoid`, the flag  `-slope` can take any slope which is seperate than the crossover point $b$.
  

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

  

## **For Figures: 2,  A2**

 You can run plotting_mainfigure_SSS_2rows_logscale_noinv.R in the "Numerical_solver_SSS_and_plotting_R" folder


**For figure 2:**

set

```

# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.050_s2_-0.050_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- FALSE 

```




**For figure A2:**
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

This script contains the analytical solution described in the appendix for the tail of the cline under heavy-tailed dispersal



## **For Figure A.8**

Run the script Drift_vs_equilbriumclineplotter.R in folder "Drift_analysis"

## **For Figure A.9 and A.10**

Run the script "plot_simulated_inference_figures.R" in folder "inference_sims"



# Peperred moth  emperical inference of histotic cline

We included all the data reported in sacherri et al, 2005.

the latadiude and longitude data for both the classical 1970s dataset and the 2005 dataset is hard coded in the script obtained from the supplement of  sacherri et al, 2005

In that script, we also use the same projection they outline in their methods to obtain a 1-dimensional cline 

## Compiling and projecting  the moth dataset

If you run, "plot_pnas_cline_and_output.R" in the folder moth_data_inference , 2 files will be generated that contain the 1-dimensional cline "carbonaria_early_table.csv" and "carbonaria_recent_table.csv"

To obtain the fit in Figure 4 for the
sigmoidal landscape, run "infer_moth_v7.py"
with setting 

## The fitting and plotting of Figure 5 and Figure A.14

**For Figure 5**

This has the sigmoidal landscape we describe in the paper so 
set 
```
SELECTION_MODEL = "bishop_linear"
```
and run the code "infer_moth_v7.py" the output will be the fitted cline with the datapoint and coordinates and selection coeffecient at each coordinate for. The file that contains this is named  
```
carbonaria_early_bishop_linear_sin0.246_sout0.372.csv
```
with fitting parameters and details printed to the console and saved in 
```
carbonaria_early_fit_summary_bishop_linear.csv
```
the run plot_lollipop_noinversion.R

```
INPUT_FILE <-"./carbonaria_early_bishop_linear_sin0.246_sout0.372.csv"
OUTPUT_PDF <- "../Figures/moth_cline_sigmoid_best.pdf"

# --- PATCH BOUNDARY (b) ---
PATCH_B_VAL <- 134.7 #(this is the fitted value; manually inputed)
```
 **For Figure A. 14** 
This is the same plot but with the wilson binomial confidence intervals for the data, run  "plot_lollipop_wilson.R"
with the same configuration as before 


## The fitting and plotting of Figure A.13


This has the step landscape we describe in the paper so 
set 
```
SELECTION_MODEL = "asym_step"
```
and run the code "infer_moth_v7.py". Similar as before but run 
 run plot_lollipop_noinversion.R to make the figure while setting 

```
INPUT_FILE <-"./carbonaria_early_asym_step_sin0.246_sout0.372.csv"
OUTPUT_PDF <- "../Figures/moth_cline_asym_best.pdf"

# --- PATCH BOUNDARY (b) ---
PATCH_B_VAL <- 137.1 #(this is the fitted value; manually inputed)
```
 
# Peperred moth  temporal inference of histotic cline

Go to a folder named "Temporal analysis".



**For Figure A.11**
This figure intalizes the 1970s cline with 3-piece bezier curve fitting like sacherri et al, 2008. To generate the temporal fitting seen in the paper, run "moth_temporal_final.py" with

```
DATA_FILE = "carbonaria_early_table.csv"
RECENT_DATA_FILE = "carbonaria_recent_table.csv"
TEMPORAL_CLINES_FILE = "temporal_cline_predictions_bezier.csv"
# Temporal analysis: 30 generations from the historical cline to the recent cline.
TEMPORAL_GENERATIONS = 30


USE_THREE_BEZIER_INITIAL_CONDITION = False
# True  -> 3 connected cubic Bezier sections describe the historical cline;
#          compare Bezier->heavy vs Bezier->diffusion with an LRT.
# False -> fit historical heavy and diffusion equilibria; compare H/H, H/D, D/D by AIC.
```

The code will fit the bezir curve and then simulate for 30 generations as described in the papers. The likelihood is calculated based on the recent data "temporal_cline_predictions_asymstep.csv"\the fit parameters with the likelihoods will be outputted in the console 



after that u can run "plot_temporal_final_cline.R"
```
INPUT_FILE <- "./temporal_cline_predictions_bezier.csv"
OUTPUT_PDF <- "./temporal_cline_fit_bezier.pdf"
``` 

**For Figure A.11**
Same as before but this time we start with by fitting the SSS equilbrium model to the historic cline like in Figure 5 using the sigmoidal lanscape and then taking the heavy-tailed maximum-likelihood fit as the intial point. Run the script  "moth_temporal_final.py" with



```
============================================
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


after that u can run "plot_temporal_final_cline.R"
```
INPUT_FILE <- "./temporal_cline_predictions_sigmoidal.csv"
OUTPUT_PDF <- "./temporal_cline_fit_sigmoidal.pdf"
``` 

# MRR experiment simulation



**For Figure A.16**

Run bishop_mrr_simulation_fixed_empirical_SSS_labels.R to reproduce the figure, refer to the main text for details.



**For Figure A.17,**



In this analysis, we simulate the MRR expermients using data collected by Bishop 1972 (refer to the paper for more details). In the folder "moth_data_and_inference", run the "bishop_emperical_cline_maker.R" to generate the equilbrium cline using bishop measured emperical moth dispersal distirbution  and under the same selection landscape used in Figure 5, and the same sampling scheme (spacing and sample sizes) as the original cline. 


Then run infer_moth_v7.py in the same folder (it is already set to the file names for the simulated cline). This will output the fitted cline as "bishop_simulated_cline_bishop_linear_sin0.246_sout0.372.csv" with the fitting parameters outputted in the console and the "_summary" file. Finally, to reproduce Figure A.17, run "plot_lollipop_noinversion.R" .


