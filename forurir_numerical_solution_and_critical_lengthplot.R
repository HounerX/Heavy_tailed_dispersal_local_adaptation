library(ggplot2)

# Parameters
L <- 2000 # Spatial domain size
N <- 4096 # Number of spatial points
dx <- L / N # Spatial step
T_max <- 5000 # Number of generations

# Compute wavenumbers
k_freq <- c(seq(0, N/2 - 1), seq(-N/2, -1)) / (N * dx)
k_angular <- 2 * pi * k_freq

# Dispersal kernels in Fourier space
hat_f_k_gaussian <- exp(-(k_angular^2) / 2) # Gaussian: variance=1, mean=0
hat_f_k_cauchy <- exp(-1 * abs(k_angular)) # Cauchy: gamma=1

simulate_p_center <- function(s, b, hat_f_k) {
  # Simulate allele frequency at center point
  x <- seq(-L / 2, L / 2 - dx, length.out = N)
  s_y <- rep(0, N)
  s_y[abs(x) < b] <- s # Positive selection inside b
  s_y[abs(x) >= b] <- -s # Negative selection outside b
  
  # Initial condition with small noise
  p_initial_mean <- 0.01
  p_initial_noise_amplitude <- 0.05
  p_xt <- p_initial_mean + p_initial_noise_amplitude * (runif(N) - 0.5)
  p_xt <- pmax(0.01, pmin(0.99, p_xt))
  
  # Time evolution
  for (t in 1:T_max) {
    g_yt <- p_xt + s_y * p_xt * (1 - p_xt) # Selection
    g_yt <- pmax(0, pmin(1, g_yt))
    hat_g_kt <- fft(g_yt) # Fourier transform
    hat_p_kt_plus_1 <- hat_g_kt * hat_f_k # Dispersal
    p_xt_plus_1 <- Re(fft(hat_p_kt_plus_1, inverse = TRUE)) / N # Inverse transform
    p_xt <- pmax(0.0, pmin(1.0, p_xt_plus_1)) # Update and clip
  }
  
  return(p_xt[(N / 2) + 1]) # Return allele frequency at center
}

find_b_star <- function(s, hat_f_k, b_min=0, b_max=500, tol=1) {
  # Find critical b* using binary search
  low <- b_min
  high <- b_max
  while (high - low > tol) {
    b_mid <- (low + high) / 2
    p_center <- simulate_p_center(s, b_mid, hat_f_k)
    if (p_center >= 0.5) { # Threshold for non-trivial cline
      high <- b_mid
    } else {
      low <- b_mid
    }
  }
  return(high)
}

# Range of s values
s_values <- seq(0.01, 0.21, by = 0.02)
b_star_gaussian <- numeric(length(s_values))
b_star_cauchy <- numeric(length(s_values))

# Run simulations
for (i in seq_along(s_values)) {
  s <- s_values[i]
  for (dispersal_type in c('gaussian', 'cauchy')) {
    hat_f_k <- if (dispersal_type == 'gaussian') hat_f_k_gaussian else hat_f_k_cauchy
    b_star <- find_b_star(s, hat_f_k)
    if (dispersal_type == 'gaussian') {
      b_star_gaussian[i] <- b_star
    } else {
      b_star_cauchy[i] <- b_star
    }
    cat(sprintf("s=%.2f, %s, b*=%.2f\n", s, dispersal_type, b_star))
  }
}

# Prepare data
gaussian_color <- 'blue'
cauchy_color <- 'orange'
b_star_gaussian <- 2 * b_star_gaussian
b_star_cauchy <- 2 * b_star_cauchy

# Compute constants to test relationships
c_values <- b_star_gaussian * sqrt(2 * s_values)
mean_c <- mean(c_values)
std_c <- sd(c_values)
k_values <- b_star_cauchy * s_values
mean_k <- mean(k_values)
std_k <- sd(k_values)

# Define s_fit for theoretical curves
s_fit <- seq(min(s_values), max(s_values), length.out = 100)

# Data frames
data_points_g <- data.frame(s = s_values, b = b_star_gaussian)
data_lines_g <- data.frame(s = s_fit, b = mean_c / sqrt(2 * s_fit))
data_points_c <- data.frame(s = s_values, b = b_star_cauchy)
data_lines_c <- data.frame(s = s_fit, b = mean_k / s_fit)

# Create plot
p <- ggplot() +
  geom_point(data = data_points_g, aes(x = s, y = b, color = "Gaussian numerical"), size = 4, shape = 16) +
  geom_line(data = data_lines_g, aes(x = s, y = b, color = "Gaussian theoretical"), size = 1) +
  geom_point(data = data_points_c, aes(x = s, y = b, color = "Cauchy numerical"), size = 4, shape = 16) +
  geom_line(data = data_lines_c, aes(x = s, y = b, color = "Cauchy theoretical"), size = 1) +
  scale_color_manual(
    name = NULL,
    values = c("Gaussian numerical" = gaussian_color, "Gaussian theoretical" = gaussian_color,
               "Cauchy numerical" = cauchy_color, "Cauchy theoretical" = cauchy_color),
    labels = c(
      "Gaussian numerical" = "IDE under Gaussian numerical solution",
      "Gaussian theoretical" = expression(Theoretical~line~Gaussian:~b^{"*"} %prop% sigma/sqrt(2*s)),
      "Cauchy numerical" = "IDE under Cauchy numerical solution",
      "Cauchy theoretical" = expression(Theoretical~line~Cauchy:~b^{"*"} %prop% gamma/s)
    )
  ) +
  guides(color = guide_legend(
    override.aes = list(
      shape = c(16, NA, 16, NA),
      linetype = c(0, 1, 0, 1),
      size = c(3, 5, 3, 5)
    )
  )) +
  labs(x = "Selection strength (s)", y = "Critical patch size needed for adaptation (2b*)") +
  theme_bw() +
  theme(
    legend.position = c(0.95, 0.95),
    legend.justification = c(1, 1),
    legend.title = element_blank(),
    legend.text = element_text(size = 14),
    axis.title = element_text(size = 16),
    axis.text = element_text(size = 12),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    plot.title = element_text(size = 18, hjust = 0.5)
  ) +
  coord_cartesian(ylim = c(0, NA))
# Add text with constants to check consistency
# p <- p + annotate("text",
#   x = min(s_values) + 0.05 * (max(s_values) - min(s_values)),
#   y = 0.95 * max(c(b_star_gaussian, b_star_cauchy)),
#   label = sprintf("Gaussian c = %.2f \u00B1 %.2f\nCauchy k = %.2f \u00B1 %.2f", mean_c, std_c, mean_k, std_k),
#   hjust = 0, vjust = 1, size = 4
# )
cat(mean_k, mean_c, '\n')

library(Cairo)
ggsave("cauchyvsgaussian_critical.pdf", plot = p, device = cairo_pdf, width = 8, height = 6, units = "in")

print(p)

























# Load necessary libraries for data manipulation and plotting
library(ggplot2)
library(dplyr)

# 1. Reorganize data into a single, tidy data frame
# This is a more robust and flexible approach than using four separate data frames.

# Combine numerical simulation results
numerical_data <- bind_rows(
  data.frame(s = s_values, b_star = b_star_gaussian, dispersal = "Gaussian", type = "Numerical"),
  data.frame(s = s_values, b_star = b_star_cauchy, dispersal = "Cauchy", type = "Numerical")
)

# Combine theoretical line data
theoretical_data <- bind_rows(
  data.frame(s = s_fit, b_star = mean_c / sqrt(2 * s_fit), dispersal = "Gaussian", type = "Theoretical"),
  data.frame(s = s_fit, b_star = mean_k / s_fit, dispersal = "Cauchy", type = "Theoretical")
)

# Combine all data into one master data frame for plotting
plot_data <- bind_rows(numerical_data, theoretical_data)

# 2. Define shared aesthetic elements for a consistent, professional look
# Define colors for the dispersal kernels
plot_colors <- c("Gaussian" = "blue", "Cauchy" = "orange")

# Define a shared theme object for a clean, academic style
academic_theme <- theme_bw() +
  theme(
    legend.position = c(0.95, 0.95),
    legend.justification = c(1, 1),
    legend.box = "vertical",
    legend.background = element_rect(fill = "white", color = "black", linewidth = 0.5),
    legend.title = element_text(size = 12, face = "bold"),
    legend.text = element_text(size = 11),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 12),
    plot.title = element_text(size = 16, hjust = 0.5),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

# 3. Create the plot using the tidy data frame and defined aesthetics
p <- ggplot(
  data = plot_data,
  # Map aesthetics: color to dispersal kernel, shape and linetype to the data type
  aes(x = s, y = b_star, color = dispersal, shape = type, linetype = type)
) +
  geom_line(linewidth = 2) +
  geom_point(size = 4) +
  
  # Manually define scales to control the appearance of lines, points, and colors
  scale_color_manual(name = "Dispersal kernel", values = plot_colors) +
  scale_shape_manual(name = "Data type", values = c("Numerical" = 16, "Theoretical" = NA)) +
  scale_linetype_manual(name = "Data type", values = c("Numerical" = "blank", "Theoretical" = "solid")) +
  
  # Add labels and title, using expression() for mathematical formatting
  labs(
    x = "Selection strength (s)",
    y = expression(paste("Critical patch size (", 2*b^"*", ")")),
    title = ""
  ) +
  coord_cartesian(ylim = c(0, NA)) + # Ensure y-axis starts at 0
  academic_theme

# Print the values and save the plot
cat(mean_k, mean_c, '\n')

library(Cairo)
ggsave("cauchyvsgaussian_critical.pdf", plot = p, device = cairo_pdf, width = 8, height = 6, units = "in")

print(p)