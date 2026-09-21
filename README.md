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
g++ -O3 -std=c++17 -I/usr/include/eigen3 clinesim_v7.cpp -o clinesim
```



### Basic usage

```bash
./clinesim MODE [OPTIONS]
```

`MODE` is required and must be the first argument. It determines the spatial selection landscape.

### Selection modes







### Command-line options

| Option         |  Default | Description                                                                                                                             |   |                                         |
| -------------- | -------: | --------------------------------------------------------------------------------------------------------------------------------------- | - | --------------------------------------- |
| `-k STRING`    |   `dexp` | Dispersal kernel. Accepted values are `dexp`, `dweibull`                                                            |   |                                         |
| `-c FLOAT`     |    `2.0` | Kernel-shape parameter. For `dexp` and `dweibull`, this controls the distributional shape. For `mixnorm`, it specifies the kurtosis.    |   |                                         |
| `-H INT`       |    `250` | Habitat half-length. The spatial domain is \([-H,H]\).                                                                                  |   |                                         |
| `-s FLOAT`     |  `0.025` | Symmetric selection magnitude. Without `-asym`, the program sets \(s_1=+s\) and \(s_2=-s\).                                             |   |                                         |
| `-asym`        |      off | Enables separate, signed selection coefficients supplied with `-s1` and `-s2`.                                                          |   |                                         |
| `-s1 FLOAT`    |        — | Selection at the patch center or inside the patch. Normally positive. Requires `-asym`.                                                 |   |                                         |
| `-s2 FLOAT`    |        — | Selection outside the patch. Normally negative. Requires `-asym`.                                                                       |   |                                         |
| `-slope FLOAT` |  `0.019` | For `sigmoid` mode only, the absolute slope at the zero crossing (                                                                      | x | =b). The actual slope is `-abs(slope)`. |
| `-dominant`    |      off | Uses the dominant-allele update \(p'=p+s(x)p(1-p)^2\). Without this flag, the additive update \(p'=p+s(x)p(1-p)\) is used.              |   |                                         |
| `-Ne INT`      |  `10000` | Effective population size used for wright-fisher  drift. Use `-Ne -1` for a deterministic simulation without drift.                   |   |                                         |
| `-b INT`       |     `10` | Patch half-width or selection-landscape parameter. Its exact meaning depends on `MODE`; see the mode table above.                       |   |                                         |
| `-gens INT`    |  `10000` | Number of generations to simulate.                                                                                                      |   |                                         |
| `-gens auto`   |        — | Runs until the largest allele-frequency change between consecutive generations is at most \(10^{-9}\). This is best used with `-Ne -1`. |   |                                         |
| `-o STRING`    | `output` | Output filename prefix. Do not include the final selection-coefficient suffix or `.csv` extension.                                      |   |                                         |
| `-seed INT`    |     `88` | Random-number seed for genetic drift. It has no effect when `-Ne -1` is used.                                                           |   |                                         |

If `-asym` is supplied, both `-s1` and `-s2` are required. In this case, any value supplied with `-s` is ignored.

If `-s1` or `-s2` is supplied without `-asym`, both values are ignored and the symmetric value supplied with `-s` is used instead with the default value.

### Dispersal kernels

* `dexp` is a generalized-normal or double-exponential kernel. `c=2` gives a Gaussian kernel, `c=1` gives a Laplace kernel, and values below 2 produce heavier tails.
* `dweibull` is a symmetric two-tailed Weibull kernel.



The kernels are standardized to have variance one in the simulator.

The simulator uses reflecting boundaries at \(-H\) and \(H\).

### Example


Run an asymmetric sigmoid landscape with dominant inheritance with habitat boundary -250 to 250  until equilibrium with slope of 0.019 at x=0 (the code automatically calculate the equivelent k parameter for the sigmoid function to achieve that as outlined in the paper):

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

The simulator writes the final allele-frequency cline to a CSV file  containing:

```text
x,allele_frequency
```
with the selection coefficients automatically appened to the file name inputed such as _s1_0.025_s2_-0.025_cline.csv


## Directory guide and reproducing the results of the paper

