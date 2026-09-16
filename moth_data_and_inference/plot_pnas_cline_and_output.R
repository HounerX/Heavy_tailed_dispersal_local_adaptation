# Full Reproduction of Saccheri et al. (2008) Figure 2
# Includes EVERY data point from supplementary tables

library(ggplot2)
library(dplyr)

# 1. Transect Parameters ------------------------------------------------------
xa <- 231.5  # Abersoch easting (km)
ya <- 328.5  # Abersoch northing (km)
xb <- 434.4  # Leeds easting (km)
yb <- 439.4  # Leeds northing (km)

V_x <- xb - xa
V_y <- yb - ya
V_length <- sqrt(V_x^2 + V_y^2)  # 202.3 km transect length

calculate_distance <- function(easting, northing) {
  t <- ((easting - xa)*V_x + (northing - ya)*V_y)/(V_x^2 + V_y^2)
  t <- pmax(0, pmin(t, 1))  # Constrain to 0-1 range
  distance <- t * V_length
  return(distance)
}

# 2. Load ALL Data from Supplementary Tables -----------------------------------
# Historical data (1959-1975) from Table S1
early_data <- tibble::tribble(
  ~easting, ~northing, ~carbonaria, ~insularia, ~typica, ~date_code,
  # Leeds (1967-1969)
  437.7, 436.6, 132, 0, 0, 67,
  # Leeds (1970-1975)
  434.4, 439.4, 275, 1, 2, 72,
  # Poynton (1973-1974)
  390.7, 383.4, 39, 1, 1, 72,
  # Stockport (1972-1973)
  390.3, 388.5, 24, 0, 1, 72,
  # Heaton Moor (1972)
  388.2, 391.8, 24, 0, 1, 72,
  # Levenshulme (1972)
  387.2, 393.4, 60, 2, 1, 72,
  # Longsight (1966-1970)
  386.3, 395.2, 302, 1, 7, 67,
  # Fallowfield (1971)
  385.9, 394.2, 13, 0, 1, 72,
  # Rusholme (1973)
  385.8, 395.1, 51, 1, 0, 72,
  # Rusholme (1970)
  385.5, 395.0, 24, 1, 0, 72,
  # Withington (1973)
  385.2, 392.9, 29, 0, 0, 72,
  # Didsbury (1973)
  385.1, 391.3, 50, 1, 1, 72,
  # Didsbury (1957-1964)
  385.0, 390.5, 406, 4, 0, 67,
  # Didsbury (1966-1970)
  384.9, 392.0, 52, 1, 1, 67,
  # Didsbury (1970-1971)
  384.9, 392.0, 106, 1, 0, 72,
  # Gatley (1966-1970)
  384.9, 387.9, 38, 2, 0, 67,
  # Gatley (1970-1973)
  384.9, 387.9, 34, 0, 0, 72,
  # Wilmslow (1966-1970)
  384.5, 380.5, 237, 0, 0, 67,
  # Didsbury (1970)
  384.3, 391.3, 13, 2, 1, 72,
  # Didsbury (1974)
  384.0, 391.0, 24, 0, 1, 72,
  # Wilmslow (1972-1974)
  382.8, 380.2, 50, 1, 1, 72,
  # Salford (1972)
  381.5, 402.1, 30, 1, 0, 72,
  # Prestwich (1966-1970)
  381.1, 404.6, 167, 2, 5, 67,
  # Prestwich (1970-1974)
  381.1, 404.6, 353, 4, 9, 72,
  # Jodrell (1966-1970)
  379.7, 370.6, 55, 2, 1, 67,
  # Jodrell (1972-1973)
  379.7, 370.6, 57, 6, 2, 72,
  # Timperley (1970-1971)
  379.5, 388.5, 31, 1, 1, 72,
  # Salford (1973)
  379.4, 400.3, 103, 4, 5, 72,
  # Sale (1972)
  378.9, 390.8, 29, 0, 1, 72,
  # Stretford (1972)
  378.7, 394.3, 12, 1, 0, 72,
  # Hale (1966-1970)
  377.7, 385.8, 66, 3, 2, 67,
  # Hale (1970-1973)
  377.7, 385.8, 169, 2, 6, 72,
  # Eccles (1972)
  377.6, 399.1, 54, 1, 2, 72,
  # Sale (1966-1970)
  376.4, 390.7, 9, 1, 0, 67,
  # Sale (1971-1972)
  376.4, 390.7, 87, 6, 1, 72,
  # Worsley (1973)
  375.8, 400.8, 68, 1, 1, 72,
  # Rostherne (1973)
  374.4, 383.8, 81, 0, 2, 72,
  # Boothstown (1972)
  372.9, 401.2, 14, 0, 0, 72,
  # Cadishead (1973-1974)
  370.9, 392.4, 22, 0, 0, 72,
  # Rixton (1973)
  367.9, 389.6, 23, 0, 0, 72,
  # Leigh (1972)
  365.2, 399.1, 32, 0, 3, 72,
  # Anderton (1974)
  364.4, 376.4, 11, 0, 0, 72,
  # Winwick (1972)
  361.7, 392.9, 24, 0, 0, 72,
  # Appleton (1973)
  361.6, 383.2, 29, 2, 0, 72,
  # Walton (1972-1973)
  360.2, 385.6, 24, 0, 1, 72,
  # Delamere (1961-1962)
  354.7, 372.1, 507, 23, 47, 67,
  # Ashton (1967-1968)
  351.5, 369.5, 211, 5, 9, 67,
  # HigherG (1965)
  347.5, 353.5, 61, 1, 12, 67,
  # Huyton (1970)
  345.1, 391.9, 78, 1, 6, 72,
  # Broadgreen (1962-1963)
  340.3, 391.0, 144, 0, 4, 67,
  # Sefton Park (1966)
  338.2, 387.7, 34, 0, 2, 67,
  # Pulford (1968)
  337.5, 358.5, 15, 1, 1, 67,
  # Liverpool (1966)
  335.6, 390.5, 17, 0, 0, 67,
  # Broughton (1964-1965)
  333.5, 363.5, 68, 0, 10, 67,
  # CaldylHB (1968)
  332.4, 386.1, 98, 1, 4, 67,
  # Bebington (1968)
  331.8, 384.1, 99, 0, 6, 67,
  # Birkenhead (1968)
  331.0, 386.6, 15, 0, 1, 67,
  # Hawarden (1963-1965)
  331.0, 363.7, 209, 1, 44, 67,
  # Prenton (1968)
  330.9, 385.5, 70, 0, 2, 67,
  # Birkenhead (1959-1965)
  330.5, 387.2, 112, 1, 7, 67,
  # Brimstage (1968)
  330.3, 382.8, 23, 0, 1, 67,
  # Oxton (1968)
  330.3, 387.8, 59, 0, 2, 67,
  # Storeton (1968)
  330.3, 384.7, 30, 0, 2, 67,
  # Neston (1969)
  330.1, 376.9, 49, 0, 2, 67,
  # Neston (1970-1974)
  330.1, 376.9, 228, 5, 32, 72,
  # Thornton (1968)
  330.0, 381.9, 64, 1, 3, 67,
  # Connahs Quay (1964)
  329.5, 369.5, 107, 0, 24, 67,
  # Bidston (1968)
  329.4, 390.4, 11, 0, 2, 67,
  # Hewall (1968)
  328.6, 382.4, 214, 6, 28, 67,
  # Pensby (1968)
  328.6, 362.9, 99, 2, 1, 67,
  # Minera (1974)
  327.7, 351.0, 35, 5, 28, 72,
  # Arrowe Park (1968)
  327.6, 385.9, 91, 2, 5, 67,
  # Buckley (1963)
  327.5, 364.5, 16, 0, 6, 67,
  # Upton (1965)
  327.5, 388.5, 45, 0, 3, 67,
  # Thingwall (1968)
  327.3, 384.1, 63, 1, 2, 67,
  # Thingwall (1971-1974)
  327.3, 384.1, 27, 1, 3, 72,
  # Upton (1968)
  327.1, 387.7, 9, 0, 1, 67,
  # Pensby (1968-1969)
  326.4, 383.7, 109, 2, 11, 67,
  # Pensby (1972-1973)
  326.4, 383.7, 26, 0, 3, 72,
  # Saughall (1968)
  326.3, 388.6, 34, 0, 2, 67,
  # Greasby (1968)
  325.7, 387.4, 13, 3, 0, 67,
  # Moreton (1968)
  325.4, 389.8, 10, 0, 3, 67,
  # Thurstaston (1968)
  324.7, 384.8, 97, 3, 5, 67,
  # Flint (1964-1965)
  324.5, 373.5, 25, 0, 9, 67,
  # Sychtyn (1964-1965)
  324.5, 366.5, 37, 0, 15, 67,
  # Meols (1961-1968)
  323.4, 389.8, 1471, 32, 185, 67,
  # Meols (1970)
  323.4, 389.8, 192, 4, 26, 72,
  # Grange (1968)
  323.3, 387.1, 7, 1, 2, 67,
  # CaldyCAC (1968)
  322.9, 385.8, 425, 4, 48, 67,
  # CaldyCAC (1974)
  322.9, 385.8, 277, 3, 33, 72,
  # Baglit (1964-1965)
  322.5, 375.5, 56, 0, 11, 67,
  # CaldyTh (1962-1963)
  322.5, 385.5, 206, 4, 27, 67,
  # Birkenhead (1968)
  322.2, 386.5, 12, 0, 2, 67,
  # Halkyn (1966)
  321.2, 371.0, 31, 1, 13, 67,
  # Gwernymynydd (1971)
  321.1, 362.4, 63, 5, 65, 72,
  # PantGlas (1971)
  320.7, 364.0, 34, 2, 24, 72,
  # Maeshafn (1976)
  320.2, 361.0, 64, 8, 58, 72,
  # Loggerheads (1963-1966)
  319.8, 362.5, 78, 3, 78, 67,
  # Loggerheads (1970-1971)
  319.8, 362.5, 21, 2, 29, 72,
  # PantYBuarth (1971)
  319.8, 364.0, 32, 2, 26, 72,
  # Llanferres (1971)
  319.4, 361.1, 13, 2, 13, 72,
  # Holywell (1961-1963)
  319.2, 375.7, 64, 1, 35, 67,
  # Hendre (1966)
  319.0, 367.6, 25, 3, 30, 67,
  # CaekMadog (1971)
  318.9, 362.6, 47, 2, 51, 72,
  # Llanferres (1971)
  318.7, 361.3, 29, 0, 32, 72,
  # Cefnbychan (1971)
  318.6, 363.9, 24, 0, 21, 72,
  # Hilbre (1968-1972)
  318.4, 388.0, 25, 0, 5, 72,
  # Clicain (1962-1964)
  317.6, 365.8, 40, 1, 50, 67,
  # Livwm (1961-1964)
  317.2, 371.2, 166, 1, 166, 67,
  # Mostyn (1961-1965)
  315.5, 378.6, 62, 1, 39, 67,
  # Craigfechan (1966)
  314.8, 354.9, 3, 1, 20, 67,
  # Llanbedr (1964-1965)
  314.8, 354.9, 24, 4, 49, 67,
  # Caerwys (1962-1963)
  313.5, 373.5, 125, 0, 161, 67,
  # FronHaul (1966)
  312.9, 366.4, 10, 0, 31, 67,
  # Tanlan (1963-1965)
  312.5, 382.6, 13, 0, 11, 67,
  # Pwllglas (1965-1966)
  311.2, 354.5, 18, 3, 104, 67,
  # Bodynys (1966-1967)
  310.5, 361.1, 27, 3, 67, 67,
  # CefnYGaden (1966)
  309.8, 350.9, 17, 1, 97, 67,
  # Clocaeong (1966-1967)
  308.4, 353.8, 31, 5, 172, 67,
  # Hendrelsaf (1965)
  307.2, 349.5, 9, 4, 104, 67,
  # Prestatyn (1963-1965)
  306.5, 382.5, 136, 5, 152, 67,
  # Llenesog (1966)
  305.8, 361.7, 1, 1, 16, 67,
  # Dyserth (1963-1965)
  305.5, 379.5, 32, 2, 52, 67,
  # ClegyrMawr (1965-1967)
  305.1, 349.1, 31, 13, 303, 67,
  # BettwsGG (1966)
  303.5, 347.5, 2, 0, 33, 67,
  # StAsaph (1964-1965)
  303.5, 374.5, 9, 0, 8, 67,
  # Cader (1965)
  301.6, 361.4, 3, 1, 22, 67,
  # Rhyl (1964)
  301.5, 381.5, 6, 0, 7, 67,
  # Llanfihangel (1965)
  299.2, 349.4, 4, 1, 35, 67,
  # Llangwm (1970)
  296.6, 344.9, 0, 0, 37, 72,
  # Pentrefoelas (1970)
  287.5, 351.3, 2, 0, 77, 72,
  # Colwyn (1964-1966)
  286.5, 378.5, 3, 0, 50, 67,
  # ConwayF (1970)
  281.1, 353.2, 1, 0, 121, 72,
  # GianConway (1965-1969)
  280.5, 376.5, 3, 2, 150, 67,
  # GianConway (1970-1975)
  280.5, 376.5, 1, 1, 139, 72,
  # CoeddDG (1971-1975)
  276.5, 367.5, 1, 1, 73, 72,
  # Roewen (1966-1969)
  275.5, 372.0, 0, 1, 66, 67,
  # Roewen (1970-1975)
  275.5, 372.0, 1, 1, 36, 72,
  # Tregarth (1962-1969)
  260.5, 368.5, 0, 0, 88, 67,
  # Tregarth (1970-1975)
  260.5, 368.5, 0, 0, 58, 72,
  # Bangor (1963-1973)
  258.5, 371.5, 1, 0, 39, 72,
  # Llangrist (1968-1969)
  244.5, 374.5, 0, 0, 24, 72,
  # Abersoch (1974-1975)
  231.5, 328.5, 0, 0, 99, 72
)

# 2002 data from Table S2
recent_data <- tibble::tribble(
  ~easting, ~northing, ~carbonaria, ~insularia, ~typica,
  # Leeds (2002)
  434.4, 439.2, 17, 0, 54,
  # Middleton (2002)
  429.5, 428.8, 27, 7, 54,
  # Kirklees (2002)
  416.9, 422.4, 6, 0, 8,
  # Boothwood (2002)
  403.4, 416.5, 8, 5, 29,
  # Ogden (2002)
  394.8, 412.2, 10, 2, 26,
  # Woodbank (2002)
  391.4, 391.4, 6, 2, 19,
  # Heaton (2002)
  383.5, 404.5, 9, 7, 37,
  # Wilmslow (2001)
  383.5, 380.0, 6, 14, 120,
  # UrmstonFikton (1998-2003)
  375.0, 394.5, 17, 3, 60,
  # Bridgewater (2002)
  372.5, 400.4, 8, 1, 45,
  # Risley (2002)
  366.5, 392.0, 5, 2, 66,
  # Haydock (2002)
  359.3, 398.3, 3, 2, 21,
  # Knowsley (2002)
  346.1, 394.4, 6, 0, 45,
  # Liverpool (2002)
  337.8, 387.5, 2, 0, 22,
  # Eastham (2002)
  336.2, 382.2, 0, 2, 22,
  # Burton (2002)
  331.4, 374.6, 1, 1, 20,
  # Wepre (2002)
  329.5, 368.2, 1, 0, 11,
  # Greasby (2002)
  326.5, 387.5, 1, 0, 12,
  # Caldy (2002)
  322.5, 386.2, 2, 2, 69,
  # Gwernymynydd (2002)
  321.4, 363.3, 2, 1, 12,
  # Mostyn (2002)
  315.2, 379.5, 0, 2, 41,
  # Llandrillo (2001-2004)
  303.5, 336.6, 0, 0, 30,
  # Trawscoed (2000-2006)
  284.6, 332.6, 1, 0, 85,
  # Pensychnant (2002-2004)
  275.1, 377.0, 0, 0, 15,
  # HenarddLlanelltyd (2003-2004)
  273.1, 319.7, 0, 0, 26,
  # Talybont (2002-2006)
  258.9, 322.0, 0, 0, 175,
  # Rhivlas (2001-2004)
  258.2, 365.9, 1, 0, 111,
  # Harlech (2001-2006)
  257.3, 331.3, 0, 0, 105,
  # TreborthBG (2001-2004)
  255.1, 371.1, 0, 0, 327,
  # Pentraeth (2001-2005)
  252.6, 378.5, 0, 0, 58,
  # Y Felinhell (2001-2004)
  251.9, 367.1, 0, 0, 101,
  # Lon Effion (2004)
  247.1, 354.6, 0, 0, 20
)


# ------------------------------------------------------------------
# 3.  Data processing: paper-style C1 axis (5-km bands)
# ------------------------------------------------------------------
library(dplyr)

# 3-a.  Pre-compute trig constants
phi      <- 20 * pi / 180          # 20° in radians
cos_phi  <- cos(phi)
sin_phi  <- sin(phi)

# 3-b.  Helper for C1 coordinate
c1_coord <- function(e, n) e * cos_phi + n * sin_phi

# 3-c.  Abersoch sets the zero point (band 0)
c1_origin <- c1_coord(231.5, 328.5)   # GR 2315 3285

# 3-d.  Unified processing function
process_data <- function(df) {
  df %>%
    mutate(
      C1        = c1_coord(easting, northing) - c1_origin,  # km east of Abersoch
      band      = floor(C1 / 5),                            # 5-km band index
      total     = carbonaria + insularia + typica,
      frequency = carbonaria / total
    ) %>% 
    filter(total > 0)
}

early_processed  <- process_data(early_data)
recent_processed <- process_data(recent_data)
# ------------------------------------------------------------------
# 4.  Publication-quality plot on the C1 axis  *with vertical lines*
# ------------------------------------------------------------------

# (re-compute steepest points first, because the plot needs them)
find_steepest_point <- function(data, span = 0.5) {
  lo <- loess(frequency ~ C1, data = data, span = span)
  grid <- seq(min(data$C1), max(data$C1), length.out = 1000)
  pred <- predict(lo, data.frame(C1 = grid))
  slope <- diff(pred) / diff(grid)
  grid[ which.max(abs(slope)) ]
}

steepest_early  <- find_steepest_point(early_processed,  span = 0.25)
steepest_recent <- find_steepest_point(recent_processed, span = 0.60)

library(ggplot2)

ggplot() +
  # Early data (1964-1969 solid, 1970-1975 open)
  geom_point(data = early_processed,
             aes(x = C1, y = frequency, shape = factor(date_code)),
             size = 2.5, colour = "#1F77B4", alpha = 0.7) +
  geom_smooth(data = early_processed,
              aes(x = C1, y = frequency),
              method = "loess", span = 0.25, formula = y ~ x, degree = 2,
              colour = "#1F77B4", linetype = "dashed", se = FALSE) +
  
  # Recent data (2000-2006)
  geom_point(data = recent_processed,
             aes(x = C1, y = frequency),
             shape = 15, size = 2.5, colour = "#D62728") +
  geom_smooth(data = recent_processed,
              aes(x = C1, y = frequency),
              method = "loess", span = 0.45, formula = y ~ x, degree = 2,
              colour = "#D62728", se = FALSE) +
  
  # ←---  vertical dashed lines at steepest slopes  ---→
  geom_vline(xintercept = steepest_early,  colour = "#1F77B4", linetype = "solid", size = 1) +
  geom_vline(xintercept = steepest_recent, colour = "#D62728",  linetype = "solid", size = 1) +
  
  scale_shape_manual(values = c(16, 1),
                     labels = c("1964-1969", "1970-1975")) +
  scale_x_continuous("Distance along C1 axis (km)",
                     limits = c(0, 240), breaks = seq(0, 240, 40),
                     expand = c(0, 0)) +
  scale_y_continuous("Frequency of carbonaria",
                     labels  = scales::percent_format(accuracy = 1),
                     limits  = c(0, 1), expand = c(0, 0)) +
  theme_classic() +
  theme(
    panel.grid.major = element_line(colour = "grey90"),
    legend.position  = c(0.82, 0.82),
    legend.title     = element_blank(),
    plot.title       = element_text(hjust = 0.5, face = "bold", size = 14),
    axis.title       = element_text(size = 12),
    axis.text        = element_text(size = 10)
  ) +
  guides(shape = guide_legend(override.aes = list(size = 3, alpha = 1)))

# ------------------------------------------------------------------
# 6.  Export 〈x-coord, frequency, total〉 tables (reflected so Leeds ≈ 0)
# ------------------------------------------------------------------
d_max <- max(c(early_processed$C1, recent_processed$C1))

make_export_table <- function(df) {
  df %>% 
    mutate(
      x_coord = C1 - d_max          # 0 at Leeds, negative westwards
    ) %>% 
    select(x_coord, frequency, total) %>% 
    arrange(x_coord)
}
early_df<-make_export_table(early_processed)
colnames(early_df)<-c("x","allele_frequency","Total")
write.csv(early_df,  "carbonaria_early_table.csv",  row.names = FALSE)

recent_df<-make_export_table(recent_processed)
colnames(recent_df)<-c("x","allele_frequency","Total")
write.csv(recent_df,  "carbonaria_recent_table.csv",  row.names = FALSE)

