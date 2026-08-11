# ============================================================
# Drift robustness of equilibrium clines
#
# Each finite-Ne replicate is compared SEPARATELY against
# the matching deterministic/theoretical equilibrium cline.
#
# Therefore each (c, b, s, Ne) combination has multiple
# independent RMSE values -- one per replicate.
#
# These replicate RMSE distributions are shown as boxplots.
# ============================================================

library(tidyverse)


# ============================================================
# USER SETTINGS
# ============================================================

THEORY_FOLDER <- "./additive_step/"
FINITE_FOLDER <- "./additive_step/Ne_check/Ne_checkreps/"

OUTPUT_PDF <- "drift_replicate_rmse_boxplot.pdf"
OUTPUT_CSV <- "drift_replicate_rmse.csv"

KEEP_C <- c(0.2,0.3)
KEEP_B <- c(15)
KEEP_S <- c(0.05,0.1)
KEEP_NE <- c(100,1000,10000)


# Expected number of independent replicates
EXPECTED_REPS <- 10


# If exact column names are known, specify them.
# Otherwise automatic detection is used.
X_COL <- NULL
P_COL <- NULL


# ============================================================
# PARSE FILENAMES
# ============================================================

parse_filename <- function(path, finite = FALSE) {
  
  fname <- basename(path)
  
  if (finite) {
    
    # Example:
    #
    # thecline_dexp_c0.2_1_b15_N100_rep001_patch_
    # s1_0.050_s2_-0.050_cline.csv
    
    m <- stringr::str_match(
      fname,
      paste0(
        "^thecline_dexp_c([0-9.]+)_1_",
        "b([0-9.]+)_",
        "N([0-9]+)_",
        "rep([0-9]+)_",
        "patch_s1_([0-9.]+)_",
        "s2_-([0-9.]+)_cline\\.csv$"
      )
    )
    
    tibble(
      file = path,
      filename = fname,
      c = as.numeric(m[, 2]),
      b = as.numeric(m[, 3]),
      Ne = as.numeric(m[, 4]),
      rep = as.integer(m[, 5]),
      s1 = as.numeric(m[, 6]),
      s2 = -as.numeric(m[, 7])
    )
    
  } else {
    
    # Example:
    #
    # thecline_dexp_c0.2_1_b15_patch_
    # s1_0.050_s2_-0.050_cline.csv
    
    m <- stringr::str_match(
      fname,
      paste0(
        "^thecline_dexp_c([0-9.]+)_1_",
        "b([0-9.]+)_",
        "patch_s1_([0-9.]+)_",
        "s2_-([0-9.]+)_cline\\.csv$"
      )
    )
    
    tibble(
      theory_file = path,
      theory_filename = fname,
      c = as.numeric(m[, 2]),
      b = as.numeric(m[, 3]),
      s1 = as.numeric(m[, 4]),
      s2 = -as.numeric(m[, 5])
    )
  }
}


# ============================================================
# LIST FILES
# ============================================================

theory_files <- list.files(
  THEORY_FOLDER,
  pattern = "\\.csv$",
  full.names = TRUE
)

finite_files <- list.files(
  FINITE_FOLDER,
  pattern = "\\.csv$",
  full.names = TRUE
)


# ============================================================
# PARSE METADATA
# ============================================================

theory_meta <- map_dfr(
  theory_files,
  parse_filename,
  finite = FALSE
) %>%
  filter(
    !is.na(c),
    c %in% KEEP_C,
    b %in% KEEP_B,
    s1 %in% KEEP_S
  )


finite_meta <- map_dfr(
  finite_files,
  parse_filename,
  finite = TRUE
) %>%
  filter(
    !is.na(c),
    c %in% KEEP_C,
    b %in% KEEP_B,
    s1 %in% KEEP_S,
    Ne %in% KEEP_NE
  )


cat("\nTheoretical clines found:", nrow(theory_meta), "\n")
cat("Finite-Ne replicate files found:", nrow(finite_meta), "\n\n")


# ============================================================
# CHECK REPLICATE COUNTS
# ============================================================

replicate_counts <- finite_meta %>%
  group_by(c, b, s1, Ne) %>%
  summarise(
    n_reps = n_distinct(rep),
    .groups = "drop"
  )


cat("Replicate counts by parameter combination:\n\n")
print(replicate_counts, n = Inf)


bad_replicates <- replicate_counts %>%
  filter(n_reps != EXPECTED_REPS)


if (nrow(bad_replicates) > 0) {
  
  warning(
    "Some parameter combinations do not contain ",
    EXPECTED_REPS,
    " replicates."
  )
  
  print(bad_replicates)
}


# ============================================================
# DETECT CSV COLUMNS
# ============================================================

get_cline_columns <- function(dat) {
  
  nm <- names(dat)
  nm_lower <- tolower(nm)
  
  
  # ----------------------------------------------------------
  # Spatial coordinate
  # ----------------------------------------------------------
  
  if (!is.null(X_COL)) {
    
    x_name <- X_COL
    
  } else {
    
    x_candidates <- c(
      "x",
      "position",
      "pos",
      "distance",
      "location",
      "space"
    )
    
    hit <- which(nm_lower %in% x_candidates)
    
    if (length(hit) > 0) {
      x_name <- nm[hit[1]]
    } else {
      x_name <- NULL
    }
  }
  
  
  # ----------------------------------------------------------
  # Allele frequency
  # ----------------------------------------------------------
  
  if (!is.null(P_COL)) {
    
    p_name <- P_COL
    
  } else {
    
    p_candidates <- c(
      "p",
      "freq",
      "frequency",
      "allele_frequency",
      "allelefreq",
      "p_final",
      "final_p"
    )
    
    hit <- which(nm_lower %in% p_candidates)
    
    if (length(hit) > 0) {
      p_name <- nm[hit[1]]
    } else {
      p_name <- NULL
    }
  }
  
  
  # ----------------------------------------------------------
  # Fallback: first two numeric columns
  # ----------------------------------------------------------
  
  numeric_cols <- nm[
    vapply(dat, is.numeric, logical(1))
  ]
  
  if (is.null(x_name) && length(numeric_cols) >= 1) {
    x_name <- numeric_cols[1]
  }
  
  if (is.null(p_name) && length(numeric_cols) >= 2) {
    p_name <- numeric_cols[2]
  }
  
  
  if (is.null(x_name) || is.null(p_name)) {
    
    stop(
      "Could not identify x and p columns.\n",
      "Set X_COL and P_COL manually at the top."
    )
  }
  
  
  list(
    x = x_name,
    p = p_name
  )
}


# ============================================================
# READ ONE CLINE
# ============================================================

read_cline <- function(file) {
  
  dat <- readr::read_csv(
    file,
    show_col_types = FALSE
  )
  
  cols <- get_cline_columns(dat)
  
  dat %>%
    transmute(
      x = as.numeric(.data[[cols$x]]),
      p = as.numeric(.data[[cols$p]])
    ) %>%
    filter(
      is.finite(x),
      is.finite(p)
    ) %>%
    arrange(x)
}


# ============================================================
# MATCH EACH FINITE-Ne REPLICATE TO THEORY
# ============================================================

matched <- finite_meta %>%
  left_join(
    theory_meta,
    by = c(
      "c",
      "b",
      "s1",
      "s2"
    )
  )


if (any(is.na(matched$theory_file))) {
  
  cat(
    "\nERROR: Some finite-Ne replicates ",
    "have no theoretical match:\n\n"
  )
  
  print(
    matched %>%
      filter(is.na(theory_file)) %>%
      select(
        filename,
        c,
        b,
        Ne,
        rep,
        s1,
        s2
      )
  )
  
  stop("Missing theoretical clines.")
}


# ============================================================
# COMPARE ONE REPLICATE TO THEORY
# ============================================================

compare_replicate_to_theory <- function(
    finite_file,
    theory_file
) {
  
  finite <- read_cline(finite_file)
  theory <- read_cline(theory_file)
  
  
  # Interpolate deterministic theory onto the finite-Ne
  # replicate's x coordinates.
  theory_interp <- approx(
    x = theory$x,
    y = theory$p,
    xout = finite$x,
    rule = 1
  )$y
  
  
  keep <- is.finite(finite$p) &
    is.finite(theory_interp)
  
  
  if (sum(keep) == 0) {
    
    stop(
      "No overlapping spatial coordinates:\n",
      finite_file,
      "\n",
      theory_file
    )
  }
  
  
  difference <- finite$p[keep] -
    theory_interp[keep]
  
  
  # ----------------------------------------------------------
  # Whole-cline RMSE for THIS replicate
  # ----------------------------------------------------------
  
  rmse <- sqrt(
    mean(
      difference^2
    )
  )
  
  
  mae <- mean(
    abs(difference)
  )
  
  
  max_abs_difference <- max(
    abs(difference)
  )
  
  
  # ----------------------------------------------------------
  # Difference at patch center
  # ----------------------------------------------------------
  
  x_keep <- finite$x[keep]
  
  center_index <- which.min(
    abs(x_keep)
  )
  
  center_difference <- difference[
    center_index
  ]
  
  
  tibble(
    rmse = rmse,
    mae = mae,
    max_abs_difference = max_abs_difference,
    center_difference = center_difference,
    center_abs_difference = abs(center_difference)
  )
}


# ============================================================
# CALCULATE ONE RMSE PER REPLICATE
# ============================================================

cat("\nCalculating replicate-specific RMSE values...\n")


results <- matched %>%
  
  mutate(
    metrics = map2(
      file,
      theory_file,
      compare_replicate_to_theory
    )
  ) %>%
  
  unnest(metrics) %>%
  
  arrange(
    c,
    b,
    s1,
    Ne,
    rep
  )


# ============================================================
# LABELS
# ============================================================

results <- results %>%
  mutate(
    
    c_label = factor(
      c,
      levels = KEEP_C,
      labels = paste0("c = ", KEEP_C)
    ),
    
    s_label = factor(
      s1,
      levels = KEEP_S,
      labels = paste0("s = ", KEEP_S)
    ),
    
    b_label = factor(
      b,
      levels = KEEP_B,
      labels = paste0("b = ", KEEP_B)
    ),
    
    Ne_label = factor(
      Ne,
      levels = KEEP_NE,
      labels = format(
        KEEP_NE,
        big.mark = ",",
        scientific = FALSE
      )
    )
  )


# ============================================================
# SAVE ALL REPLICATE RMSE VALUES
# ============================================================

write_csv(
  results,
  OUTPUT_CSV
)


cat("\nReplicate-specific RMSE values:\n\n")

print(
  results %>%
    select(
      c,
      b,
      s = s1,
      Ne,
      rep,
      rmse,
      mae,
      max_abs_difference,
      center_abs_difference
    ),
  n = Inf
)


# ============================================================
# SUMMARY FOR CHECKING
# ============================================================

rmse_summary <- results %>%
  group_by(
    c,
    b,
    s1,
    Ne
  ) %>%
  summarise(
    n = n(),
    mean_rmse = mean(rmse),
    median_rmse = median(rmse),
    sd_rmse = sd(rmse),
    .groups = "drop"
  )


cat("\nRMSE distribution summary:\n\n")
print(rmse_summary, n = Inf)


# ============================================================
# BOXPLOT
#
# Rows    = c
# Columns = selection strength s
# x-axis  = Ne
# boxes   = replicate RMSE distribution
#
# If multiple b values are included, b is shown using fill.
# ============================================================

p <- ggplot(
  results,
  aes(
    x = Ne_label,
    y = rmse,
    fill = b_label
  )
) +
  
  geom_boxplot(
    width = 0.65,
    outlier.shape = NA,
    position = position_dodge(
      width = 0.75
    )
  ) +
  
  # Show the actual replicate RMSE values as well
  geom_point(
    aes(
      group = b_label
    ),
    position = position_jitterdodge(
      jitter.width = 0.10,
      dodge.width = 0.75
    ),
    size = 1.7,
    alpha = 0.6
  ) +
  
  facet_grid(
    c_label ~ s_label
  ) +
  
  labs(
    x = expression(N[e]),
    y = "RMSE from deterministic equilibrium cline",
    fill = "Patch half-width",
    title = ""
  ) +
  
  theme_classic(
    base_size = 13
  ) +
  
  theme(
    
    strip.background = element_blank(),
    
    strip.text = element_text(
      size = 12,
      face = "bold"
    ),
    
    axis.title = element_text(
      size = 13
    ),
    
    axis.text = element_text(
      size = 11
    ),
    
    legend.title = element_text(
      size = 11
    ),
    
    legend.text = element_text(
      size = 10
    ),
    
    plot.title = element_text(
      size = 14,
      face = "bold"
    ),
    
    legend.position = "right"
  )


print(p)


# ============================================================
# SAVE
# ============================================================

ggsave(
  OUTPUT_PDF,
  plot = p,
  width = 9,
  height = 7,
  device = cairo_pdf
)


cat(
  "\nSaved boxplot:\n",
  OUTPUT_PDF,
  "\n"
)

cat(
  "Saved individual replicate RMSE values:\n",
  OUTPUT_CSV,
  "\n"
)