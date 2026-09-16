# Bishop movement data -> equilibrium cline -> binomial samples
# Uses base R. Put the sampling CSV in your working directory.

# Settings
SEED_KERNEL <- 1323L
SEED_COUNTS <- 1324L

N_KERNEL_MOTHS <- 1433L
SURVIVAL_MIN <- 0.30
SURVIVAL_MAX <- 0.75
KERNEL_BW_KM <- 0.1           # Fixed smoothing bandwidth h, in km

S_IN <- 0.246
S_OUT <- 0.372                # Magnitude of negative selection outside
B <- 137.127
K <- 0.128

DX <- 0.1
DOMAIN_BOUND <- 250
MAX_GENERATIONS <- 100000L
EQUILIBRIUM_TOL <- 1e-12
CONSECUTIVE_CONVERGED <- 200

SAMPLING_FILE <- "carbonaria_early_table.csv"
OUTPUT_CSV <- "bishop_simulated_cline.csv"

# Bishop's nightly movement distribution
BISHOP_INNER_DISTANCE_KM <- c(0.415, 1.83, 2.58, 3.40, 4.60)
BISHOP_COUNTS <- c(98, 16, 1, 11, 1)
BISHOP_OUTER_DISTANCE_KM <- c(5.5, 6.5)
BISHOP_OUTER_PROB <- c(0.048, 0.032)

INNER_MASS <- 1 - sum(BISHOP_OUTER_PROB)
BISHOP_DISTANCE_KM <- c(BISHOP_INNER_DISTANCE_KM, BISHOP_OUTER_DISTANCE_KM)
BISHOP_MOVEMENT_PROB <- c(
  INNER_MASS * BISHOP_COUNTS / sum(BISHOP_COUNTS),
  BISHOP_OUTER_PROB
)

# Retain each historical sampling record, including repeated locations.
sampling_data <- read.csv(SAMPLING_FILE)
SAMPLE_X <- sampling_data$x
SAMPLE_N <- as.integer(sampling_data$Total)

# Each moth moves before its survival trial. Its survival probability
# stays fixed throughout its lifetime.
simulate_lifetime_x <- function(n_moths, survival) {
  displacement <- numeric(n_moths)
  alive <- seq_len(n_moths)
  
  while (length(alive) > 0L) {
    n_alive <- length(alive)
    distance <- sample(
      BISHOP_DISTANCE_KM, size = n_alive, replace = TRUE,
      prob = BISHOP_MOVEMENT_PROB
    )
    theta <- runif(n_alive, 0, 2 * pi)
    displacement[alive] <- displacement[alive] + distance * cos(theta)
    alive <- alive[runif(n_alive) < survival[alive]]
  }
  displacement
}

set.seed(SEED_KERNEL)
survival_per_moth <- runif(
  N_KERNEL_MOTHS, min = SURVIVAL_MIN, max = SURVIVAL_MAX
)
lifetime_x <- simulate_lifetime_x(N_KERNEL_MOTHS, survival_per_moth)

# Fit a symmetric density with fixed bandwidth h = 0.1 km.
# Extend the kernel eight bandwidths beyond the largest displacement.
kernel_half_cells <- ceiling((max(abs(lifetime_x)) + 8 * KERNEL_BW_KM) / DX)
kernel_x <- seq.int(-kernel_half_cells, kernel_half_cells) * DX
n_density <- as.integer(2^ceiling(log2(max(2048, 4 * length(kernel_x)))))

kernel_fit <- density(
  c(lifetime_x, -lifetime_x), bw = KERNEL_BW_KM, kernel = "gaussian",
  from = min(kernel_x), to = max(kernel_x), n = n_density
)
kernel_density <- approx(kernel_fit$x, kernel_fit$y, xout = kernel_x)$y
kernel_density <- pmax(0, (kernel_density + rev(kernel_density)) / 2)
kernel_mass <- kernel_density * DX
kernel_mass <- kernel_mass / sum(kernel_mass)

# Spatial grid and sigmoidal selection landscape
# Solve both halves of the patch, with zero frequency at and beyond the ends.
domain_half_cells <- as.integer(round(DOMAIN_BOUND / DX))
x <- seq.int(-domain_half_cells, domain_half_cells) * DX
n_x <- length(x)
boundary <- c(1L, n_x)

s_x <- S_IN - (S_IN + S_OUT) * plogis(
  K * (abs(x) - B) - log(S_OUT / S_IN)
)

# Compute dispersal by convolution, padding with zeros to avoid wraparound.
n_fft <- as.integer(2^ceiling(log2(n_x + length(kernel_mass) - 1L)))
kernel_fft <- fft(c(kernel_mass, numeric(n_fft - length(kernel_mass))))
convolution_indices <- kernel_half_cells + seq_len(n_x)

migrate <- function(p_current) {
  padded <- c(p_current, numeric(n_fft - n_x))
  convolved <- Re(fft(fft(padded) * kernel_fft, inverse = TRUE)) / n_fft
  convolved[convolution_indices]
}

# One generation of the additive IDE
forward_step <- function(p_current) {
  p_next <- migrate(p_current) + s_x * p_current * (1 - p_current)^2
  p_next[boundary] <- 0
  
  if (any(!is.finite(p_next)) || min(p_next) < -1e-10 ||
      max(p_next) > 1 + 1e-10) {
    stop("The IDE produced frequencies outside [0,1].")
  }
  pmin(1, pmax(0, p_next))
}

# Iterate until the cline stops changing.
p <- plogis(-K * (abs(x) - B))
p[boundary] <- 0
stable_steps <- 0L
converged <- FALSE

for (generation in seq_len(MAX_GENERATIONS)) {
  p_next <- forward_step(p)
  max_change <- max(abs(p_next - p))
  p <- p_next
  
  stable_steps <- if (max_change < EQUILIBRIUM_TOL) stable_steps + 1L else 0L
  if (stable_steps >= CONSECUTIVE_CONVERGED) {
    converged <- TRUE
    break
  }
}

if (!converged || max(abs(forward_step(p) - p)) >= EQUILIBRIUM_TOL) {
  stop("Equilibrium was not reached; increase MAX_GENERATIONS.")
}

# Draw carbonaria phenotype counts at the historical locations and sample sizes.
p_sample <- approx(x, p, xout = SAMPLE_X)$y
q_sample <- p_sample * (2 - p_sample)

set.seed(SEED_COUNTS)
carbonaria_count <- rbinom(length(SAMPLE_X), size = SAMPLE_N, prob = q_sample)

# allele_frequency is the sampled carbonaria phenotype frequency.
# deterministic_allele_frequency is the equilibrium allele frequency p.
# Python uses the latter to generate replicates in MRR_simulated_cline mode.
simulated_data <- data.frame(
  x = SAMPLE_X,
  allele_frequency = carbonaria_count / SAMPLE_N,
  Total = SAMPLE_N,
  deterministic_allele_frequency = p_sample
)
write.csv(simulated_data, file = OUTPUT_CSV, row.names = FALSE)
cat("Equilibrium after", generation, "generations. Saved", OUTPUT_CSV, "\n")

# Plot the equilibrium cline and sampled phenotype frequencies.
half <- x >= min(SAMPLE_X) & x <= max(SAMPLE_X)
q_equilibrium <- p * (2 - p)

plot(
  simulated_data$x, simulated_data$allele_frequency,
  type = "n", xlim = range(SAMPLE_X), ylim = c(-0.025, 1.025),
  xaxs = "i", yaxs = "i", las = 1,
  xlab = "Position along transect (km)",
  ylab = "Carbonaria phenotype frequency",
  main = "Bishop-based equilibrium cline"
)
lines(x[half], q_equilibrium[half], col = "#E41A1C", lwd = 2.5)
points(simulated_data$x, simulated_data$allele_frequency,
       pch = 21, bg = "grey75", col = "black", cex = 0.65)
legend(
  "topleft",
  legend = c("Equilibrium phenotype frequency",
             "Binomial sample (historical sample sizes)"),
  col = c("#E41A1C", "black"), lty = c(1, NA), lwd = c(2.5, NA),
  pch = c(NA, 21), pt.bg = c(NA, "grey75"), pt.cex = c(NA, 0.8),
  bty = "n", cex = 0.85
)
