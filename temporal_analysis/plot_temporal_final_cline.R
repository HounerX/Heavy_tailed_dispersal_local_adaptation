# ==============================================================================
# TEMPORAL CLINE FIT — R VERSION OF THE PYTHON TEMPORAL FIGURE
# ==============================================================================
# Run the Python fitting script first. It writes:
#   temporal_cline_predictions.csv
#
# This R script plots the same series shown by Python:
#   - 1970s observations and fitted initial cline(s)
#   - 2002 observations
#   - fitted cline(s) after 30 generations
#
# It automatically handles either Python mode:
#   USE_THREE_BEZIER_INITIAL_CONDITION = TRUE  -> Bezier, BH, BD
#   USE_THREE_BEZIER_INITIAL_CONDITION = FALSE -> early heavy/diffusion, HH, HD, DD
# ==============================================================================

library(ggplot2)
library(dplyr)
library(readr)
library(scales)

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------

INPUT_FILE <- "./temporal_cline_predictions_sigmoidal.csv"
OUTPUT_PDF <- "./temporal_cline_fit_sigmoidal.pdf"
OUTPUT_PNG <- "./temporal_cline_fit_R.png"

# Same displayed western half as the Python figure.
PLOT_X_MIN <- -250
PLOT_X_MAX <- 0

FONT_SIZE_BASE <- 15
FONT_FAMILY <- "sans"

# Preserve the original R figure's main visual language.
COLOR_HEAVY         <- "#E41A1C"
COLOR_DIFFUSION     <- "#377EB8"
COLOR_BEZIER        <- "gray50"
COLOR_OBSERVED      <- "black"

# -----------------------------------------------------------------------------
# 2. LOAD AND VALIDATE THE PYTHON OUTPUT
# -----------------------------------------------------------------------------

if (!file.exists(INPUT_FILE)) {
  stop(
    paste0(
      "File not found: ", INPUT_FILE, "\n",
      "Run the updated Python fitting script first; it creates ",
      "temporal_cline_predictions.csv."
    )
  )
}

data <- read_csv(INPUT_FILE, show_col_types = FALSE)

required_columns <- c(
  "x", "frequency", "series", "series_type",
  "timepoint", "fit_mode", "sample_size"
)
missing_columns <- setdiff(required_columns, names(data))
if (length(missing_columns) > 0) {
  stop(
    "Python output is missing required columns: ",
    paste(missing_columns, collapse = ", ")
  )
}

fit_modes <- unique(na.omit(data$fit_mode))
if (length(fit_modes) != 1) {
  stop(
    "Expected exactly one fit_mode in the Python output; found: ",
    paste(fit_modes, collapse = ", ")
  )
}

plot_data <- data %>%
  filter(
    is.finite(x), is.finite(frequency),
    x >= PLOT_X_MIN, x <= PLOT_X_MAX
  ) %>%
  mutate(frequency = pmin(pmax(frequency, 0), 1))

df_lines <- plot_data %>%
  filter(series_type %in% c("initial_fit", "temporal_fit"))

df_obs <- plot_data %>%
  filter(series_type == "observed") %>%
  mutate(
    sample_size = if_else(
      is.finite(sample_size) & sample_size > 0,
      sample_size,
      1
    )
  )

if (nrow(df_lines) == 0 || nrow(df_obs) == 0) {
  stop("The Python output must contain both fitted curves and observed data.")
}

# -----------------------------------------------------------------------------
# 3. SERIES ORDER AND AESTHETICS
# -----------------------------------------------------------------------------

all_line_order <- c(
  "1970s 3-piece Bezier",
  "1970s heavy fit",
  "1970s diffusion fit",
  "BH: Bezier -> heavy",
  "BD: Bezier -> diffusion",
  "HH", "HD", "DD"
)

line_colors <- c(
  "1970s 3-piece Bezier"     = COLOR_BEZIER,
  "1970s heavy fit"          = COLOR_HEAVY,
  "1970s diffusion fit"      = COLOR_DIFFUSION,
  "BH: Bezier -> heavy"      = COLOR_HEAVY,
  "BD: Bezier -> diffusion"  = COLOR_DIFFUSION,
  "HH"                       = COLOR_HEAVY,
  "HD"                       = COLOR_DIFFUSION,
  "DD"                       = COLOR_DIFFUSION
)

line_types <- c(
  "1970s 3-piece Bezier"     = "solid",
  "1970s heavy fit"          = "solid",
  "1970s diffusion fit"      = "solid",
  "BH: Bezier -> heavy"      = "dashed",
  "BD: Bezier -> diffusion"  = "dashed",
  "HH"                       = "dashed",
  "HD"                       = "dashed",
  "DD"                       = "dotdash"
)

line_widths <- c(
  "1970s 3-piece Bezier"     = 1.2,
  "1970s heavy fit"          = 1.5,
  "1970s diffusion fit"      = 1.5,
  "BH: Bezier -> heavy"      = 2.0,
  "BD: Bezier -> diffusion"  = 1.5,
  "HH"                       = 2.0,
  "HD"                       = 1.5,
  "DD"                       = 1.5
)

observed_order <- c("1970s observed", "2002 observed")
point_fills <- c(
  "1970s observed" = COLOR_OBSERVED,
  "2002 observed"  = COLOR_OBSERVED
)
point_shapes <- c(
  "1970s observed" = 21,
  "2002 observed"  = 22
)

line_order <- all_line_order[all_line_order %in% unique(df_lines$series)]
point_order <- observed_order[observed_order %in% unique(df_obs$series)]

unknown_lines <- setdiff(unique(df_lines$series), names(line_colors))
unknown_points <- setdiff(unique(df_obs$series), names(point_fills))
if (length(unknown_lines) > 0 || length(unknown_points) > 0) {
  stop(
    "Unrecognized series in Python output: ",
    paste(c(unknown_lines, unknown_points), collapse = ", ")
  )
}

df_lines <- df_lines %>%
  mutate(series = factor(series, levels = line_order))
df_obs <- df_obs %>%
  mutate(series = factor(series, levels = point_order))

# -----------------------------------------------------------------------------
# 4. TEMPORAL CLINE FIGURE
# -----------------------------------------------------------------------------

p_temporal <- ggplot() +
  geom_line(
    data = df_lines,
    aes(
      x = x,
      y = frequency,
      color = series,
      linetype = series,
      linewidth = series,
      group = series
    ),
    lineend = "butt"
  ) +
  geom_point(
    data = df_obs,
    aes(
      x = x,
      y = frequency,
      fill = series,
      shape = series,
      size = sample_size
    ),
    color = "white",
    stroke = 0.8,
    alpha = 0.82
  ) +
  scale_color_manual(
    name = NULL,
    breaks = line_order,
    values = line_colors[line_order]
  ) +
  scale_linetype_manual(
    name = NULL,
    breaks = line_order,
    values = line_types[line_order]
  ) +
  scale_linewidth_manual(
    name = NULL,
    breaks = line_order,
    values = line_widths[line_order],
    guide = "none"
  ) +
  scale_fill_manual(
    name = NULL,
    breaks = point_order,
    values = point_fills[point_order]
  ) +
  scale_shape_manual(
    name = NULL,
    breaks = point_order,
    values = point_shapes[point_order],
    guide = "none"
  ) +
  scale_size_continuous(range = c(2.2, 5.2), guide = "none") +
  scale_x_continuous(
    name = "x (km)",
    breaks = pretty_breaks(n = 6),
    expand = expansion(mult = c(0, 0))
  ) +
  scale_y_continuous(
    name = "Carbonaria phenotype frequency",
    limits = c(0, 1),
    breaks = seq(0, 1, by = 0.2),
    expand = expansion(mult = c(0, 0.02))
  ) +
  coord_cartesian(xlim = c(PLOT_X_MIN, PLOT_X_MAX), clip = "off") +
  guides(
    color = guide_legend(
      order = 1,
      override.aes = list(
        linewidth = unname(line_widths[line_order]),
        linetype = unname(line_types[line_order])
      )
    ),
    linetype = "none",
    fill = guide_legend(
      order = 2,
      override.aes = list(
        shape = unname(point_shapes[point_order]),
        size = 4,
        color = "white",
        alpha = 1
      )
    )
  ) +
  theme_minimal(base_size = FONT_SIZE_BASE, base_family = FONT_FAMILY) +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.5),
    legend.position = "top",
    legend.box = "vertical",
    legend.margin = margin(0, 0, 4, 0),
    axis.title = element_text(color = "black"),
    axis.text = element_text(color = "black"),
    plot.margin = margin(8, 12, 8, 8)
  )

print(p_temporal)

ggsave(
  OUTPUT_PDF,
  plot = p_temporal,
  width = 9.0,
  height = 6.7,
  bg = "white"
)
ggsave(
  OUTPUT_PNG,
  plot = p_temporal,
  width = 9.0,
  height = 6.7,
  dpi = 300,
  bg = "white"
)

cat("\nFit mode:", fit_modes, "\n")
cat("Saved temporal cline plot to:", OUTPUT_PDF, "\n")
cat("Saved temporal cline plot to:", OUTPUT_PNG, "\n")
