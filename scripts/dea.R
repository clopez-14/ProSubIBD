library(limma)
library(tidyverse)
library(tableone)

# working directory set to the project root with .Rproj file

options(max.print = 100000) # prevent truncation of output in console

command_args <- commandArgs(trailingOnly = TRUE)

if (length(command_args) < 3) {
  stop("Usage: Rscript dea.R <dataset> <disease> <seed>")
}

dataset <- command_args[1]
disease <- command_args[2]
seed <- command_args[3]

# disease lowercase
preprocessed_dir <- file.path("data", dataset, "preprocessed", tolower(disease))

# FOR IBDOME
if (dataset == "ibdome") {
  cat("Running DEA for IBDome dataset and disease:", disease, "\n")
  metadata_path <- file.path(preprocessed_dir, "metadata.csv")
  ibdome_metadata <- read.csv(metadata_path)
} else {
  stop("This script is only configured to run for the IBDome dataset.")
}


# set variables to factor and change "" to NA
# Cluster Phenotypes
preexisting_conditions <- c(
  "preexisting_diabetes_mellitus",
  "preexisting_arterial_hypertension",
  "preexisting_coronary_heart_disease",
  "preexisting_osteoporosis",
  "preexisting_depression",
  "preexisting_autoimmune_disease",
  "preexisting_malignant_tumor"
)

riskfactors <- c(
  "riskfactor_pedigree",
  "riskfactor_nicotine",
  "riskfactor_birth_control_pill"
)

steroid <- c("steroids_disease_onset")

clinical_vars <- c("age", "sex")

# set preexisting conditions to factor
ibdome_metadata <- ibdome_metadata %>%
  mutate(across(all_of(preexisting_conditions), as.factor))

# set risk factors to factor
ibdome_metadata <- ibdome_metadata %>%
  mutate(riskfactor_pedigree = na_if(riskfactor_pedigree, ""))

ibdome_metadata <- ibdome_metadata %>%
  mutate(across(all_of(riskfactors), as.factor))

# set steroid to factor
ibdome_metadata <- ibdome_metadata %>%
  mutate(across(all_of(steroid), as.factor))

ibdome_metadata <- ibdome_metadata %>%
  mutate(sex = na_if(sex, ""))

ibdome_metadata$sex <- as.factor(ibdome_metadata$sex)

# compute age as sample year - birth year
ibdome_metadata <- ibdome_metadata %>%
  mutate(sample_year = as.numeric(
    format(as.Date(date, format = "%Y-%m-%d"), "%Y")
  )) %>%
  mutate(birth_year = as.numeric(birth_year)) %>%
  mutate(age = sample_year - birth_year)

# Extract labels
# dir name is outputs/model_results/seed_<seed>/ibdome_<disease>
dir_name <- file.path(
  "outputs", "model_results", paste0("seed_", seed), paste0(dataset),
  paste0("ibdome_", disease)
)

# append seed to directory name
print(paste("Loading model labels from directory:", dir_name))

cat("Loading IBDome labels from", dir_name, "\n")
model_labels <- read.csv(file.path(dir_name, "model_labels.csv"))

idx <- model_labels$subject_id
metadata <- ibdome_metadata %>% filter(subject_id %in% idx)

metadata <- metadata %>%
  inner_join(model_labels %>% select(subject_id, consensus_labels),
    by = "subject_id"
  )


unique_labels <- unique(metadata$consensus_labels)
n_clusters <- length(unique_labels)
cluster_names <- paste0("C", seq_len(n_clusters))

print(paste("Number of clusters:", n_clusters))

metadata$consensus_label <- factor(metadata$consensus_labels,
  levels = unique_labels,
  labels = cluster_names
)

# load proteomics data of these patients
proteomics_path <- file.path(
  preprocessed_dir,
  "combat_corrected.csv"
)
ibdome_proteomics <- read.csv(proteomics_path, check.names = FALSE)

proteomics <- ibdome_proteomics %>%
  filter(subject_id %in% idx)



for (lab in cluster_names) {
  cat(lab, "AGE:")
  cluster_df <- metadata[metadata$consensus_label == lab, ]
  age_mean <- mean(cluster_df$age, na.rm = TRUE)
  age_sd <- sd(cluster_df$age, na.rm = TRUE)
  cat("Mean: ", age_mean, ",   SD: ", age_sd, "\n")
}

cat_vars <- c("sex", preexisting_conditions, riskfactors, steroid)
cont_vars <- c("age")
group_var <- "consensus_label"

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

cat_check <- check_small_counts(metadata, cat_vars, group_var)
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

norm_check <- check_normality(metadata, cont_vars, group_var)
print(norm_check)
nonnormal_vars <- norm_check %>% filter(nonnormal) %>% pull(var)

# Computing p-values for clinical variables between discovered subtypes
tab1 <- CreateTableOne(
  vars = c(clinical_vars, preexisting_conditions, riskfactors, steroid),
  strata = "consensus_label",
  data = metadata,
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
save_dir <- file.path(dir_name, "r_results")
# ensure directory exists
if (!dir.exists(save_dir)) {
  dir.create(save_dir, recursive = TRUE)
}

write.csv(clinical_summary,
  file.path(save_dir, "clinical_summary.csv"),
  row.names = TRUE
)

# writexl::write_xlsx(
#   clinical_summary,
#   file.path(save_dir, "clinical_summary.xlsx")
# )

# DEA using Limma

# align matrix
proteomics <- proteomics[match(
  metadata$subject_id,
  proteomics$subject_id
), ]
print(head(colnames(proteomics)))

proteins_only <- subset(proteomics, select = -subject_id)
proteins_only <- t(as.matrix(proteins_only))
print(head(rownames(proteins_only)))

# one intercept per subtype (no intercept model - cleaner contrasts)
subtype <- metadata$consensus_label

design <- model.matrix(~ 0 + subtype)
colnames(design) <- levels(subtype)

# fit LM
fit <- lmFit(proteins_only, design)

pairwise_comparisons <- combn(cluster_names, 2, simplify = FALSE)
contrast_names <- sapply(
  pairwise_comparisons,
  function(pair) paste0(pair[1], "_vs_", pair[2])
)
contrast_exprs <- sapply(
  pairwise_comparisons,
  function(pair) paste0(pair[1], " - ", pair[2])
)

contrasts_mat <- makeContrasts(
  contrasts = contrast_exprs,
  levels = design
)

colnames(contrasts_mat) <- contrast_names

fit2 <- contrasts.fit(fit, contrasts_mat)
fit2 <- eBayes(fit2)

comparisons <- colnames(contrasts_mat)
results_list <- lapply(comparisons, function(coef) {
  topTable(fit2,
    coef = coef, number = Inf,
    adjust.method = "BH", sort.by = "P"
  ) |>
    tibble::rownames_to_column("protein") |>
    dplyr::mutate(comparison = coef)
})

names(results_list) <- comparisons

all_results <- dplyr::bind_rows(results_list)
write.csv(all_results,
  file.path(save_dir, "full_limma.csv"),
  row.names = FALSE
)

# significant results only adjusted p-value < 0.05 and logFC > 0.5 or < -0.5
sig_results <- all_results %>%
  dplyr::filter(adj.P.Val < 0.05 & (logFC > 0.5 | logFC < -0.5))

# sort by logFC descending
sig_results <- sig_results %>%
  dplyr::arrange(desc(logFC))

write.csv(sig_results,
  file.path(save_dir, "significant_limma.csv"),
  row.names = FALSE
)

# writexl::write_xlsx(
#   all_results,
#   file.path(save_dir, "limma.xlsx")
# )

# Global decision table: +1 = up, -1 = down, 0 = ns
decisions <- decideTests(fit2,
  method = "global",
  adjust.method = "BH",
  p.value = 0.05
)

summary(decisions)

decision_summary <- as.data.frame(summary(decisions))
write.csv(decision_summary,
  file.path(save_dir, "limma_decision_summary.csv"),
  row.names = TRUE
)

# omnibus test: which proteins different across
# any of the n groups (not just one specific pairwise comparison)

if (ncol(contrasts_mat) > 1) {
  cat("Performing omnibus F-test for", ncol(contrast_exprs), "comparisons\n")
  f_results <- topTable(fit2,
    number = Inf,
    adjust.method = "BH",
    sort.by = "F"
  ) |>
    tibble::rownames_to_column("protein")

  write.csv(f_results,
    file.path(save_dir, "limma_omnibus_F.csv"),
    row.names = FALSE
  )
} else {
  cat("Only one pairwise contrast exists (n_clusters = 2)
   skipping omnibus F-test\n")
}

cat("DEA completed for", dataset, "dataset and disease:", disease, "\n")
