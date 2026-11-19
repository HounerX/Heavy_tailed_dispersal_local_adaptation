  library(ggplot2)
  
  set.seed(1)
  
  L <- 2000
  N <- 16384
  dx <- L / N
  T_max <- 5000
  s_values <- seq(0.03, 0.20, by = 0.01)
  s_ref <- 0.20
  
  k <- 2 * pi * c(seq(0, N / 2 - 1), seq(-N / 2, -1)) / L
  hat_f <- list(
    Gaussian = exp(-k^2 / 2),
    Cauchy = exp(-abs(k))
  )
  x <- seq(-L / 2, L / 2 - dx, length.out = N)
  
  b_star <- matrix(
    NA_real_, nrow = length(s_values), ncol = length(hat_f),
    dimnames = list(NULL, names(hat_f))
  )
  
  for (i in seq_along(s_values)) {
    s <- s_values[i]
    
    for (kernel in names(hat_f)) {
      low <- 0
      high <- 500
      
      while (high - low > 0.01) {
        mid <- (low + high) / 2
        s_x <- ifelse(abs(x) < mid, s, -s)
        
        p <- 0.01 + 0.05 * (runif(N) - 0.5)
        p <- pmax(0.01, pmin(0.99, p))
        
        for (t in seq_len(T_max)) {
          q <- pmax(0, pmin(1, p + s_x * p * (1 - p)))
          p <- Re(fft(fft(q) * hat_f[[kernel]], inverse = TRUE)) / N
          p <- pmax(0, pmin(1, p))
        }
        
        center_index <- N %/% 2 + 1L       # Grid point at x = 0
        center_frequency <- p[center_index]
        target_frequency <- 0.10
        
        if (center_frequency >= target_frequency) {
          # This patch reached 10% at its center.
          # Try a smaller patch next.
          high <- mid
        } else {
          # This patch did not reach 10% at its center.
          # Try a larger patch next.
          low <- mid
        }
        
        
        }
      
      b_star[i, kernel] <- high
    }
    
    cat(sprintf(
      "s = %.2f | Gaussian b* = %.4f | Cauchy b* = %.4f\n",
      s, b_star[i, "Gaussian"], b_star[i, "Cauchy"]
    ))
  }
  
  ref_index <- which.min(abs(s_values - s_ref))
  b_scaled <- sweep(b_star, 2, b_star[ref_index, ], `/`)
  s_fit <- seq(min(s_values), max(s_values), length.out = 300)
  
  numerical_data <- data.frame(
    s = rep(s_values, 2),
    patch_size = c(b_scaled[, "Gaussian"], b_scaled[, "Cauchy"]),
    label = rep(c("Gaussian numerical", "Cauchy numerical"), each = length(s_values))
  )
  
  theory_data <- data.frame(
    s = rep(s_fit, 2),
    patch_size = c(
      (1 / sqrt(2 * s_fit)) / (1 / sqrt(2 * s_ref)),
      (1 / s_fit) / (1 / s_ref)
    ),
    label = rep(c("Gaussian theoretical", "Cauchy theoretical"), each = length(s_fit))
  )
  
  cat(sprintf(
    "\nReference s = %.2f | Gaussian 2b* = %.4f | Cauchy 2b* = %.4f\n",
    s_ref, 2 * b_star[ref_index, "Gaussian"], 2 * b_star[ref_index, "Cauchy"]
  ))
  
  plot_colors <- c(
    "Gaussian numerical" = "blue",
    "Gaussian theoretical" = "blue",
    "Cauchy numerical" = "#E41A1C",
    "Cauchy theoretical" = "#E41A1C"
  )
  legend_labels <- expression(
    "Gaussian dispersal cline numerical solution",
    Gaussian~theory*":"~2*b^"*" %prop% frac(1, sqrt(2*s)),
    "Cauchy dispersal cline numerical solution",
    Cauchy~theory*":"~2*b^"*" %prop% frac(1, s)
  )
  y_margin <- 0.035 * max(numerical_data$patch_size, theory_data$patch_size)

  # Canvas is drawn at 2x its printed size and included in the paper with
  #   \includegraphics[scale=0.5]{cauchyvsgaussian_critical.pdf}
  # Every size below is (printed size) x fig_scale, so after the 0.5 scaling:
  # axis titles 9 pt, legend text 9 pt, tick labels 8 pt. Printed figure is 6.0 x 3.4 in.
  fig_scale  <- 2
  fig_width  <- 6   * fig_scale   # inches
  fig_height <- 3.4 * fig_scale   # inches

  p <- ggplot() +
    geom_line(
      data = theory_data,
      aes(s, patch_size, color = label),
      linewidth = 0.8 * fig_scale,
      lineend = "butt"
    ) +
    geom_point(
      data = numerical_data,
      aes(s, patch_size, color = label),
      size = 1.9 * fig_scale,
      alpha = 0.9
    ) +
    scale_color_manual(
      values = plot_colors,
      breaks = names(plot_colors),
      labels = legend_labels,
      name = NULL
    ) +
    guides(color = guide_legend(
      keywidth = grid::unit(1.0, "lines"),
      keyheight = grid::unit(0.7, "lines"),
      override.aes = list(
        shape = c(16, NA, 16, NA),
        linetype = c("blank", "solid", "blank", "solid"),
        linewidth = c(0, 0.8, 0, 0.8) * fig_scale,
        size = c(1.9, 0, 1.9, 0) * fig_scale,
        alpha = c(0.9, 1, 0.9, 1)
      )
    )) +
    labs(
      x = expression(paste("Selection strength (", italic(s), ")")),
      y = expression("Scaled critical patch length  " * frac(b^"*" * (s), b^"*" * (0.2)))
    ) +
    coord_cartesian(
      xlim = c(0.03, 0.20),
      ylim = c(-y_margin, NA),
      expand = FALSE,
      clip = "off"
    ) +
    scale_x_continuous(
      breaks = c(0.03, 0.05, 0.10, 0.15, 0.20),
      labels = c("0.03", "0.05", "0.10", "0.15", "0.20"),
      expand = c(0, 0)
    ) +
    scale_y_continuous(
      breaks = function(lim) {
        z <- pretty(c(0, lim[2]), n = 6)
        z[z >= 0 & z <= lim[2]]
      },
      expand = expansion(mult = c(0, 0.04))
    ) +
    theme_classic() +
    theme(
      axis.line = element_line(color = "black", linewidth = 0.4 * fig_scale),
      axis.ticks = element_line(color = "black", linewidth = 0.35 * fig_scale),
      axis.title = element_text(size = 9 * fig_scale, color = "black"),
      axis.text = element_text(size = 8 * fig_scale, color = "black"),
      legend.position = c(1, 0.99),
      legend.justification = c(1, 1),
      legend.background = element_blank(),   # transparent: don't fade the curves behind it
      legend.margin = margin(0, 0, 0, 0),
      legend.spacing.y = grid::unit(0.1, "lines"),
      legend.text = element_text(size = 9 * fig_scale),   # same as axis titles
      plot.margin = margin(4 * fig_scale, 8 * fig_scale, 4 * fig_scale, 4 * fig_scale)
    )

  ggsave(
    "../figures/cauchyvsgaussian_critical.pdf", p,
    device = grDevices::cairo_pdf,
    width = fig_width, height = fig_height, units = "in"
  )
  print(p)