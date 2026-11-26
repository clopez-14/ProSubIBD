# EDA comparing the age and sex of CD patients between IBDome and UKB datasets (only patients included in modelling)
library(tidyverse)
library(tableone)


ibdome_data_dir <- file.path("data", "ibdome", "preprocessed", "cd")
ukb_data_dir <- file.path("data", "ukb", "preprocessed", "cd")

ibdome_metadata <- read.csv(file.path(ibdome_data_dir, "metadata.csv"))
ukb_metadata <- read.csv(file.path(ukb_data_dir, "metadata.csv"))

# map ukb sex to match ibdome sex: 0 = female, 1 = male
ukb_metadata <- ukb_metadata %>%
  mutate(sex = case_when(
    sex == 0 ~ "female",
    sex == 1 ~ "male",
    TRUE ~ NA_character_
  ))

# compute age as sample year - birth year
ibdome_metadata <- ibdome_metadata %>%
  mutate(sample_year = as.numeric(
    format(as.Date(date, format = "%Y-%m-%d"), "%Y")
  )) %>%
  mutate(birth_year = as.numeric(birth_year)) %>%
  mutate(age = sample_year - birth_year)


# use age and sex from ukb_metadata and ibdome_metadata
ibdome_metadata <- ibdome_metadata %>%
  select(subject_id, age, sex)
  
ibdome_metadata <- ibdome_metadata %>%
  mutate(sex = na_if(sex, ""))

ukb_metadata <- ukb_metadata %>%
  select(id, age, sex)

# rename id column to subject_id for consistency and convert to string
ukb_metadata <- ukb_metadata %>%
  rename(subject_id = id)

ukb_metadata$subject_id <- as.character(ukb_metadata$subject_id)

# combine the two datasets into one dataframe
combined_metadata <- bind_rows(
  ibdome_metadata %>% mutate(dataset = "IBDome"),
  ukb_metadata %>% mutate(dataset = "UKB")
)

cat_vars <- c("sex")
cont_vars <- c("age")

group_var <- "dataset"

# ---- 1. Categorical: flag variables whose chi-square assumptions fail --------
check_small_counts <- function(df, vars, group, min_expected = 5) {
  purrr::map_dfr(vars, function(v) {
    tab <- table(df[[v]], df[[group]])          # NAs are excluded by default
    if (nrow(tab) < 2 || ncol(tab) < 2) {
      return(tibble(var = v, min_observed = NA, min_expected = NA, small = NA))
    }
    exp <- suppressWarnings(chisq.test(tab)$expected)
    tibble(
      var          = v,
      min_observed = min(tab),
      min_expected = round(min(exp), 2),
      small        = min(exp) < min_expected,   # any expected cell count below threshold
    )
  })
}

cat_check <- check_small_counts(combined_metadata, cat_vars, group_var)
print(cat_check)
small_count_vars <- cat_check %>% filter(small %in% TRUE) %>% pull(var)

# ---- 2. Continuous: flag non-normal variables (per cluster) -------------------
# sample skewness without extra packages (moment-based)
skew <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) < 3) return(NA_real_)
  m <- mean(x)
  mean((x - m)^3) / mean((x - m)^2)^1.5
}

check_normality <- function(df, vars, group, alpha = 0.05) {
  purrr::map_dfr(vars, function(v) {
    df %>%
      filter(!is.na(.data[[v]]), !is.na(.data[[group]])) %>%
      group_by(.data[[group]]) %>%
      summarise(
        n        = n(),
        shapiro_p = if (n() >= 3 && n() <= 5000) shapiro.test(.data[[v]])$p.value else NA_real_,
        skewness = skew(.data[[v]]),
        .groups  = "drop"
      ) %>%
      summarise(
        var        = v,
        min_n      = min(n),
        min_shapiro_p = min(shapiro_p, na.rm = TRUE),
        max_abs_skew  = max(abs(skewness)),
        nonnormal  = any(shapiro_p < alpha, na.rm = TRUE)
      )
  })
}

norm_check <- check_normality(combined_metadata, cont_vars, group_var)
print(norm_check)
nonnormal_vars <- norm_check %>% filter(nonnormal) %>% pull(var)

# Create a summary table of the clinical variables
# Computing p-values for clinical variables between discovered subtypes
tab1 <- CreateTableOne(
  vars = c(cat_vars, cont_vars),
  strata = "dataset",
  data = combined_metadata,
  test = TRUE
)


# save clinical variable summary table
clinical_summary <- print(tab1,
  exact = small_count_vars,
  nonnormal = nonnormal_vars,
  addOverall = TRUE,
  showAllLevels = TRUE,
  noSpaces = TRUE,
  quote = FALSE,
  missing = TRUE,
  printToggle = FALSE
)

clinical_summary <- as.data.frame(clinical_summary)

# save dir
save_dir <- file.path("outputs", "cohort_comparison")
# ensure directory exists
if (!dir.exists(save_dir)) {
  dir.create(save_dir, recursive = TRUE)
}

write.csv(clinical_summary,
  file.path(save_dir, "clinical_summary.csv"),
  row.names = TRUE
)
