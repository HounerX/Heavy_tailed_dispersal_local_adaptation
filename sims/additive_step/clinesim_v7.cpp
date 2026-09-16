// -----------------------------------------------------------------------------
// clinesim.cpp  — Continuous-space cline simulator
//    • dexp     : generalized normal (“double-exponential”)  [default]
//    • dweibull : symmetric two-tailed Weibull
//    • mixnorm  : mixture of N(0,1) and N(0,sigma*^2) matching kurtosis c
//
// Patch-allele convention:
//    p(x) is the patch-adapted allele.
//    For patch:
//        inside patch  -> s = +s1
//        outside patch -> s = s2, where s2 should be negative
//
//    For vshape/ramp:
//        x = 0      -> s = +s1
//        |x| = b    -> s = 0
//        farther out -> clipped at s2, where s2 should be negative
//
//    For sigmoid:
//        x = 0          -> approximately s1
//        |x| = b        -> exactly 0
//        far outside    -> approximately s2, where s2 should be negative
//        -slope controls the target negative slope at |x| = b.
//        Internally:
//            k = |slope| * (s1 + |s2|) / (s1 * |s2|)
//
// Prints a progress message every 100 generations.
// -----------------------------------------------------------------------------

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <numeric>
#include <cmath>
#include <string>
#include <iomanip>
#include <random>
#include <chrono>
#include <algorithm>
#include "Eigen/Dense"

using namespace Eigen;
using namespace std;

/*======================================================================
  Global grid spacing
  ======================================================================*/
double STEP_SIZE = 0.1;

/*======================================================================
  Kernel choice
  ======================================================================*/
enum class KernelType { DEXP, DWEIBULL, MIXNORM };
static KernelType KERNEL = KernelType::DEXP;

/*----------------------------------------------------------------------
  Dispersal kernels
  ----------------------------------------------------------------------*/

// Generalized normal / double-exponential with shape c and scale alpha
inline double dexp_kernel(double x, double c, double alpha)
{
    return (c / (2.0 * alpha * tgamma(1.0 / c)))
           * exp(-pow(fabs(x / alpha), c));
}

// Symmetric two-tailed Weibull
inline double dweibull_kernel(double x, double c, double alpha, int moment = 0)
{
    const double x_abs   = fabs(x) + 1e-8;
    const double inner   = x_abs / alpha;
    const double density = (c / alpha) * pow(inner, c - 1.0)
                           * exp(-pow(inner, c)) / 2.0;

    return (moment == 0) ? density : pow(x, moment) * density;
}

// Mixture of N(0,1) and N(0,sigma2), scaled by alpha
inline double mixnorm_kernel(double x, double c, double alpha, int moment = 0)
{
    double bounded_c = std::max(3.0, c);

    double p = 1.0;
    double sigma2 = 1.0;

    if (bounded_c > 3.001) {
        p = 1.0 - 2.0 / bounded_c;
        sigma2 = (bounded_c - 2.0)
                 + sqrt(1.5 * (bounded_c - 2.0) * (bounded_c - 3.0));
    }

    double sd1 = alpha;
    double sd2 = alpha * sqrt(sigma2);

    const double inv_sqrt_2pi = 0.3989422804014327;

    double f1 = (inv_sqrt_2pi / sd1) * exp(-0.5 * x * x / (sd1 * sd1));
    double f2 = (inv_sqrt_2pi / sd2) * exp(-0.5 * x * x / (sd2 * sd2));

    double density = p * f1 + (1.0 - p) * f2;

    return (moment == 0) ? density : pow(x, moment) * density;
}

// Unified dispatcher
inline double kernel(double x, double c, double alpha, int moment = 0)
{
    switch (KERNEL)
    {
        case KernelType::DEXP:
            return dexp_kernel(x, c, alpha);

        case KernelType::DWEIBULL:
            return dweibull_kernel(x, c, alpha, moment);

        case KernelType::MIXNORM:
            return mixnorm_kernel(x, c, alpha, moment);

        default:
            return 0.0;
    }
}

/*======================================================================
  Numerical integration: adaptive Simpson rule
  ======================================================================*/

double adaptive_simpsons(double a, double b, double c, double alpha,
                         double tol, int max_depth, int depth = 0)
{
    double m  = (a + b) / 2.0;
    double h  = b - a;

    double fa = kernel(a, c, alpha);
    double fb = kernel(b, c, alpha);
    double fm = kernel(m, c, alpha);

    double S = (h / 6.0) * (fa + 4.0 * fm + fb);

    double d  = (a + m) / 2.0;
    double e  = (m + b) / 2.0;
    double fd = kernel(d, c, alpha);
    double fe = kernel(e, c, alpha);

    double S1 = (h / 12.0)
                * (fa + 4.0 * fd + 2.0 * fm + 4.0 * fe + fb);

    if (depth >= max_depth || fabs(S1 - S) <= 15.0 * tol) {
        return S1 + (S1 - S) / 15.0;
    }

    return adaptive_simpsons(a, m, c, alpha, tol / 2.0, max_depth, depth + 1)
         + adaptive_simpsons(m, b, c, alpha, tol / 2.0, max_depth, depth + 1);
}

double integrate(double a, double b, double c, double alpha)
{
    const double tol       = 1e-8;
    const int    max_depth = 20;

    return adaptive_simpsons(a, b, c, alpha, tol, max_depth);
}


/*======================================================================
  Build dispersal matrix

  Convention:

      D(j,i) = probability that an individual starting at location j
               disperses to location i.

  Therefore:

      p_new(i) = sum_j D(j,i) * p_old(j)

  and, using Eigen column vectors:

      p_new = D.transpose() * p_old

  Each ROW of D is therefore a probability distribution of destinations
  from one source location and should sum to 1.
  ======================================================================*/

MatrixXd make_dispersal_matrix(double c, int habitat_size)
{
    double alpha;

    if (KERNEL == KernelType::DEXP) {
        alpha = sqrt(tgamma(1.0 / c) / tgamma(3.0 / c));

    } else if (KERNEL == KernelType::DWEIBULL) {
        alpha = 1.0 / sqrt(tgamma(1.0 + 2.0 / c));
 
    } else { // mixed normal 
        double bounded_c = std::max(3.0, c);

        double p = 1.0;
        double sigma2 = 1.0;

        if (bounded_c > 3.001) {
            p = 1.0 - 2.0 / bounded_c;
            sigma2 = (bounded_c - 2.0)
                     + sqrt(1.5 * (bounded_c - 2.0)
                            * (bounded_c - 3.0));
        }

        double unscaled_variance =
            p * 1.0 + (1.0 - p) * sigma2;

        alpha = 1.0 / sqrt(unscaled_variance);
    }

    const int num_steps =
        static_cast<int>(2 * habitat_size / STEP_SIZE) + 1;

    /*
      Spatial grid:

          index:      0       ...      middle      ...    N-1
          position:  -H       ...        0         ...     H
    */

    vector<double> steps(num_steps);

    for (int i = 0; i < num_steps; ++i) {
        steps[i] = -habitat_size + i * STEP_SIZE;
    }

    /*
      Discretized jump distribution.

      jump_distribution[m] is the probability of making a displacement
      represented by steps[m].
    */

    vector<double> jump_distribution(num_steps, 0.0);

    for (int m = 0; m < num_steps; ++m)
    {
        double a = steps[m] - STEP_SIZE / 2.0;
        double b = steps[m] + STEP_SIZE / 2.0;

        jump_distribution[m] = integrate(a, b, c, alpha);
    }

    /*
      Normalize the discretized jump distribution.
    */

    double sum = accumulate(
        jump_distribution.begin(),
        jump_distribution.end(),
        0.0
    );

    for (double &prob : jump_distribution) {
        prob /= sum;
    }

    /*
      D(j,i):

          j = source location
          i = destination location
    */

    MatrixXd D = MatrixXd::Zero(num_steps, num_steps);

    /*
      Loop over SOURCE locations.
    */

    for (int j = 0; j < num_steps; ++j)
    {
        double source_loc = steps[j];

        /*
          From source j, consider every possible dispersal displacement.
        */

        for (int m = 0; m < num_steps; ++m)
        {
            double jump = steps[m];

            /*
              Unbounded proposed destination.
            */

            double destination_loc = source_loc + jump;

            /*
              Reflect the OVERSHOOT at the boundaries.

              Right boundary:

                  H + d  ->  H - d

              Therefore:

                  destination = 2H - destination

              Left boundary:

                  -H - d -> -H + d

              Therefore:

                  destination = -2H - destination
            */

            if (destination_loc > habitat_size) {
                destination_loc =
                    2.0 * habitat_size - destination_loc;
            }
            else if (destination_loc < -habitat_size) {
                destination_loc =
                    -2.0 * habitat_size - destination_loc;
            }

            /*
              Convert physical destination coordinate into grid index i.
            */

            int i = static_cast<int>(
                (destination_loc + habitat_size)
                / STEP_SIZE + 0.5
            );

            /*
              Add this jump probability to migration from source j
              into destination i.

              += is necessary because multiple jumps may reflect onto
              the same destination.
            */

            if (i >= 0 && i < num_steps) {
                D(j, i) += jump_distribution[m];
            }
        }
    }

    return D;
}


/*======================================================================
  Selection, drift, and I/O helpers
  ======================================================================*/

inline double stable_logistic(double z)
{
    if (z >= 0.0) {
        double ez = exp(-z);
        return 1.0 / (1.0 + ez);
    } else {
        double ez = exp(z);
        return ez / (1.0 + ez);
    }
}

double selection_coeff(int position_x, double s1, double s2, int boundary,
                       const string& type_cline, int middle,
                       double sigmoid_target_slope)
{
    double cord_x = (position_x - middle) * STEP_SIZE;

    // Step patch:
    //   inside patch  -> s1
    //   outside patch -> s2
    // For patch allele, use s1 > 0 and s2 < 0.
    if (type_cline == "patch") {
        return (fabs(cord_x) <= boundary) ? s1 : s2;
    }

    // Old ramp / linear / vshape model:
    //   x = 0      -> +s1
    //   |x| = b    -> 0
    //   farther out -> clipped at s2, where s2 is negative
    //
    // This is NOT the compressed interpolation from s1 at x=0 to s2 at |x|=b.
    // The zero-crossing is exactly at |x| = b.
    if (type_cline == "vshape")
    {
        double b_val = static_cast<double>(boundary);
        double x_abs = fabs(cord_x);

        if (b_val <= 1e-12) {
            return s2;
        }

        double raw_s = s1 * (1.0 - x_abs / b_val);

        if (raw_s > s1) return s1;
        if (raw_s < s2) return s2;

        return raw_s;
    }

    // Smooth patch:
    //   center -> s1
    //   far outside -> s2
    if (type_cline == "smoothpatch")
    {
        double sigma = static_cast<double>(boundary);

        if (sigma <= 1e-12) {
            return s2;
        }

        return s2 + (s1 - s2) * exp(-pow(cord_x, 2) / (2.0 * sigma * sigma));
    }

    // Standard two-environment:
    //   left side -> s1
    //   right side -> s2
    if (type_cline == "standard") {
        return (cord_x > 0) ? s2 : s1;
    }

    // Sigmoid patch:
    //
    // This is the Bishop-style patch-centered sigmoid, not a left/right cline.
    //
    // It uses signed patch-allele selection:
    //   s1 > 0 inside / near center
    //   s2 < 0 outside
    //
    // Define out_mag = |s2|.
    //
    //     fraction = logistic(k * (|x| - b) - log(out_mag / s1))
    //
    //     s(x) = s1 + (s2 - s1) * fraction
    //
    // This construction guarantees:
    //   s(|x| = b) = 0
    //
    // and the derivative at the zero-crossing is:
    //
    //   ds/d|x| at |x| = b = -k * s1 * out_mag / (s1 + out_mag)
    //
    // Therefore, to match a target negative slope -a, with a > 0:
    //
    //   k = a * (s1 + out_mag) / (s1 * out_mag)
    //
    // Example using Bishop-style values:
    //   s1    = 0.246
    //   s2    = -0.372 
    //   slope = 0.019 #bishop slope 
    //   k     = 0.019 * (0.246 + 0.372) / (0.246 * 0.372) ≈ 0.128
    if (type_cline == "sigmoid")
    {
        double b_val = static_cast<double>(boundary);
        double x_abs = fabs(cord_x);

        if (b_val <= 1e-12) {
            return s2;
        }

        const double eps = 1e-12;

        double in_mag  = std::max(s1, eps);
        double out_mag = std::max(-s2, eps);

        double slope_mag = fabs(sigmoid_target_slope);
        if (slope_mag <= eps) {
            slope_mag = 0.019;
        }

        double k_sigmoid = slope_mag * (in_mag + out_mag) / (in_mag * out_mag);
        double shift     = log(out_mag / in_mag);
        double z         = k_sigmoid * (x_abs - b_val) - shift;
        double fraction  = stable_logistic(z);

        return s1 + (s2 - s1) * fraction;
    }

    return 0.0;
}

double drift_effect(double p, int Ne, mt19937& gen)
{
    if (Ne == -1) {
        return p;
    }

    p = std::min(1.0, std::max(0.0, p));

    binomial_distribution<int> binom(2 * Ne, p);
    return binom(gen) / (2.0 * Ne);
}

void output_cline(const VectorXd& pop, const string& filename)
{
    ofstream out(filename);

    if (!out.is_open()) {
        cerr << "Error: Could not open output file " << filename << endl;
        return;
    }

    out << "x,allele_frequency\n";

    double pos = -((static_cast<double>(pop.size()) - 1) / 2.0) * STEP_SIZE;

    for (int i = 0; i < pop.size(); ++i)
    {
        out << pos << ',' << pop[i] << '\n';
        pos += STEP_SIZE;
    }
}

/*======================================================================
  Command-line help
  ======================================================================*/

void show_help()
{
    cout <<
"Usage: ./clinesim MODE [OPTIONS]\n"
"Modes: patch | vshape | smoothpatch | standard | sigmoid\n"
"Options:\n"
"  -k STRING      Dispersal kernel: dexp | dweibull | mixnorm  (default: dexp)\n"
"  -c FLOAT       Shape parameter / kurtosis parameter c (default: 2.0)\n"
"  -H INT         Habitat half-length (default: 250)\n"
"  -s FLOAT       Symmetric patch-allele selection magnitude.\n"
"                 Uses s1=+s and s2=-s when -asym is not set.\n"
"  -asym          Enable explicit signed selection coefficients\n"
"  -s1 FLOAT      Selection at patch center / inside patch. Use positive value.\n"
"  -s2 FLOAT      Selection outside patch. Use negative value.\n"
"  -slope FLOAT   For sigmoid only: target absolute zero-crossing slope.\n"
"                 The actual slope at |x|=b is -abs(slope).\n"
"                 Default: 0.019. Bishop-style example:\n"
"                 ./clinesim sigmoid -asym -s1 0.246 -s2 -0.372 -slope 0.019\n"
"  -dominant      Use dominant patch-allele update: p + s p(1-p)^2\n"
"  -Ne INT        Effective population size (-1 => deterministic)\n"
"  -b INT         Boundary / zero-crossing parameter for vshape/sigmoid (default: 10)\n"
"  -gens INT|auto Number of generations (default: 10000).\n"
"                 Use auto to stop when max |p(t+1)-p(t)| <= 0.001.\n"
"  -o STRING      Output filename prefix (default: output)\n"
"  -seed INT      RNG seed (default: 88)\n";
}

/*======================================================================
  MAIN
  ======================================================================*/

int main(int argc, char* argv[])
{
    string  mode                  = "patch";
    double  c                     = 2.0;
    int     habitat_size          = 250;
    double  s_default             = 0.025;
    int     Ne                    = 10000;
    int     boundary              = 10;
    int     generations           = 10000;
    bool    auto_generations      = false;
    const double equilibrium_eps  = 0.000000001;
    string  out_prefix            = "output";
    int     seed                  = 88;
    string  kernel_arg            = "dexp";
    double  sigmoid_target_slope  = 0.019;

    bool    asym_flag             = false;
    double  s1                    = 0.0;
    double  s2                    = 0.0;
    bool    s1_set                = false;
    bool    s2_set                = false;
    bool    s_flag_set            = false;
    bool    slope_set             = false;

    bool    dominant_flag         = false;

    if (argc < 2) {
        show_help();
        return 1;
    }

    mode = argv[1];

    for (int i = 2; i < argc; ++i)
    {
        string arg = argv[i];

        if      (arg == "-k"        && i + 1 < argc) kernel_arg            = argv[++i];
        else if (arg == "-c"        && i + 1 < argc) c                     = stod(argv[++i]);
        else if (arg == "-H"        && i + 1 < argc) habitat_size          = stoi(argv[++i]);
        else if (arg == "-s"        && i + 1 < argc) {
            s_default = stod(argv[++i]);
            s_flag_set = true;
        }
        else if (arg == "-asym") {
            asym_flag = true;
        }
        else if (arg == "-s1"       && i + 1 < argc) {
            s1 = stod(argv[++i]);
            s1_set = true;
        }
        else if (arg == "-s2"       && i + 1 < argc) {
            s2 = stod(argv[++i]);
            s2_set = true;
        }
        else if (arg == "-slope"    && i + 1 < argc) {
            sigmoid_target_slope = stod(argv[++i]);
            slope_set = true;
        }
        else if (arg == "-dominant") {
            dominant_flag = true;
        }
        else if (arg == "-Ne"       && i + 1 < argc) Ne           = stoi(argv[++i]);
        else if (arg == "-b"        && i + 1 < argc) boundary     = stoi(argv[++i]);
        else if (arg == "-gens"     && i + 1 < argc) {
            string gens_arg = argv[++i];
            if (gens_arg == "auto") {
                auto_generations = true;
            } else {
                generations = stoi(gens_arg);
                auto_generations = false;
            }
        }
        else if (arg == "-o"        && i + 1 < argc) out_prefix   = argv[++i];
        else if (arg == "-seed"     && i + 1 < argc) seed         = stoi(argv[++i]);
        else {
            show_help();
            return 1;
        }
    }

    if (!(mode == "patch" ||
          mode == "vshape" ||
          mode == "smoothpatch" ||
          mode == "standard" ||
          mode == "sigmoid"))
    {
        cerr << "Unknown mode \"" << mode
             << "\". Choose patch, vshape, smoothpatch, standard, or sigmoid.\n";
        return 1;
    }

    double final_s1, final_s2;

    if (asym_flag)
    {
        if (s_flag_set) {
            cout << "[WARNING] -asym flag is active. Ignoring -s ("
                 << s_default << "). Using signed -s1 and -s2 instead.\n";
        }

        if (!s1_set || !s2_set)
        {
            cerr << "\n[ERROR] Asymmetric mode (-asym) is enabled but selection coefficients are missing.\n"
                 << "        You must specify both -s1 and -s2.\n"
                 << "        Example for patch allele: ./clinesim sigmoid -asym -s1 0.246 -s2 -0.372 -slope 0.019\n\n";
            return 1;
        }

        final_s1 = s1;
        final_s2 = s2;
    }
    else
    {
        if (s1_set || s2_set) {
            cout << "[WARNING] -asym flag is NOT active. Ignoring -s1/-s2. "
                 << "Using -s as a symmetric magnitude.\n";
        }

        // Patch-allele convention:
        //   center / inside patch: +s
        //   outside plateau:      -s
        final_s1 =  s_default;
        final_s2 = -s_default;
    }

    if (final_s1 <= 0.0) {
        cout << "[WARNING] final_s1 is not positive. For patch allele, usually use s1 > 0.\n";
    }

    if (final_s2 >= 0.0) {
        cout << "[WARNING] final_s2 is not negative. For patch allele, usually use s2 < 0.\n";
    }

    if (mode == "sigmoid")
    {
        if (!slope_set) {
            cout << "[INFO] sigmoid mode: -slope was not provided. Using default slope magnitude 0.019.\n";
        }

        if (sigmoid_target_slope < 0.0) {
            cout << "[INFO] sigmoid mode: negative -slope supplied. Using abs(-slope) as the target magnitude.\n";
        }

        if (final_s1 <= 0.0 || final_s2 >= 0.0) {
            cerr << "\n[ERROR] sigmoid mode expects patch-allele signs: s1 > 0 and s2 < 0.\n"
                 << "        Example: ./clinesim sigmoid -asym -s1 0.246 -s2 -0.372 -slope 0.019\n\n";
            return 1;
        }
    }

    ostringstream format_s;
    format_s << fixed << setprecision(3);
    format_s << out_prefix << "_s1_" << final_s1 << "_s2_" << final_s2;
    out_prefix = format_s.str();

    if      (kernel_arg == "dexp")     KERNEL = KernelType::DEXP;
    else if (kernel_arg == "dweibull") KERNEL = KernelType::DWEIBULL;
    else if (kernel_arg == "mixnorm")  KERNEL = KernelType::MIXNORM;
    else
    {
        cerr << "Unknown kernel \"" << kernel_arg
             << "\". Choose \"dexp\", \"dweibull\", or \"mixnorm\".\n";
        return 1;
    }

    mt19937 gen(seed);

    MatrixXd D = make_dispersal_matrix(c, habitat_size);

    int demes  = D.rows();
    int middle = demes / 2;

    VectorXd pop = VectorXd::Zero(demes);

    // Patch-allele initial condition:
    //   patch-like modes start with p=1 in the central patch.
    //   standard starts with p=1 on the right side.
    //
    // sigmoid is now treated as a patch-style model, not a left/right model.
    if (mode == "patch" || mode == "smoothpatch" || mode == "vshape" || mode == "sigmoid")
    {
        for (int i = 0; i < demes; ++i)
        {
            double cord_x = (i - middle) * STEP_SIZE;

            if (fabs(cord_x) <= boundary) {
                pop[i] = 1.0;
            }
        }
    }
    else
    {
        for (int i = middle; i < demes; ++i) {
            pop[i] = 1.0;
        }
    }

    cout << "Running " << mode << " mode with " << kernel_arg << " kernel.\n";
    cout << "Patch-allele convention: p is favored in the patch.\n";
    cout << "Selection: s1=" << final_s1 << ", s2=" << final_s2 << "\n";

    if (mode == "vshape") {
        cout << "vshape/ramp: s(0)=s1, s(|x|=b)=0, outside clipped at s2.\n";
    }

    if (mode == "sigmoid") {
        double in_mag  = std::max(final_s1, 1e-12);
        double out_mag = std::max(-final_s2, 1e-12);
        double slope_mag = fabs(sigmoid_target_slope);
        if (slope_mag <= 1e-12) slope_mag = 0.019;

        double k_sigmoid = slope_mag * (in_mag + out_mag) / (in_mag * out_mag);

        cout << "sigmoid patch: s(0)≈s1, s(|x|=b)=0, far outside≈s2.\n";
        cout << "sigmoid target slope at |x|=b: ds/d|x| = -"
             << slope_mag << "\n";
        cout << "sigmoid internally computed k = " << k_sigmoid << "\n";
    }

    cout << "Selection update: " << (dominant_flag ? "dominant" : "additive") << "\n";

    if (auto_generations) {
        cout << "Generation mode: auto; equilibrium tolerance = "
             << equilibrium_eps << "\n";

        if (Ne != -1) {
            cout << "[WARNING] -gens auto with finite Ne includes stochastic drift. "
                 << "For deterministic equilibrium use -Ne -1.\n";
        }
    }

    long long g = 0;

    while (auto_generations || g < generations)
    {
        VectorXd previous_pop;

        if (auto_generations) {
            previous_pop = pop;
        }

        // Selection
        for (int i = 0; i < demes; ++i)
        {
            double w = selection_coeff(
                i,
                final_s1,
                final_s2,
                boundary,
                mode,
                middle,
                sigmoid_target_slope
            );

            double p = pop[i];

            double updated_p;

            if (dominant_flag)
            {
                // Weak-selection dominant patch-allele update:
                //   Delta p = s(x) p (1-p)^2
                //
                // This matches the R weak dominant reaction:
                //   g(p;s) = s p (1-p)^2
                updated_p = p + p * (1.0 - p) * (1.0 - p) * w;
            }
            else
            {
                // Additive approximation:
                //   Delta p = s(x) p (1-p)
                updated_p = p + p * (1.0 - p) * w;
            }

            // Safety clamp before drift/dispersal.
            pop[i] = std::min(1.0, std::max(0.0, updated_p));
        }

        // Drift
        if (Ne != -1)
        {
            for (int i = 0; i < demes; ++i) {
                pop[i] = drift_effect(pop[i], Ne, gen);
            }
        }

        // Dispersal
	pop = D.transpose() * pop;

        // Safety clamp after matrix multiplication.
        for (int i = 0; i < demes; ++i) {
            pop[i] = std::min(1.0, std::max(0.0, pop[i]));
        }

        ++g;

        if (g % 100 == 0) {
            cout << "Generation " << g << " completed\r" << flush;
        }

        if (auto_generations)
        {
            double max_error = (pop - previous_pop).cwiseAbs().maxCoeff();

            if (max_error <= equilibrium_eps)
            {
                cout << "\nEquilibrium reached at generation " << g
                     << " (max error = " << max_error
                     << " <= " << equilibrium_eps << ").\n";
                break;
            }
        }
    }

    cout << endl;

    string filename = out_prefix + "_cline.csv";
    output_cline(pop, filename);

    cout << "Simulation completed. Results saved to "
         << filename << "\n";

    return 0;
}