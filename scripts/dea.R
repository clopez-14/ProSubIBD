library(limma)
library(tidyverse)
library(tableone)

# working directory set to the project root with .Rproj file

options(max.print = 100000) # prevent truncation of output in console

# FOR IBDOME
ibdome_metadata <- read.csv("data/ibdome/raw/subject_level_metadata.csv")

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
cd_dir <- tail(sort(
  list.dirs("outputs/model_results/ibdome_CD",
    recursive = FALSE,
    full.names = TRUE
  )
), 1)

cat("Loading IBDome CD labels from", cd_dir, "\n")

ibdome_cd_labels <- read.csv(
  file.path(
    cd_dir, "model_labels.csv"
  )
)

uc_dir <- tail(sort(
  list.dirs(
    "outputs/model_results/ibdome_UC",
    recursive = FALSE, full.names = TRUE
  )
), 1)
cat("Loading IBDome UC labels from", uc_dir, "\n")
ibdome_uc_labels <- read.csv(
  file.path(
    uc_dir, "model_labels.csv"
  )
)

ibdome_cd_idx <- ibdome_cd_labels$subject_id
ibdome_cd_metadata <- ibdome_metadata %>% filter(subject_id %in% ibdome_cd_idx)

# take consensus labels from ibdome_cd_labels
ibdome_cd_metadata <- ibdome_cd_metadata %>%
  inner_join(ibdome_cd_labels %>% select(subject_id, consensus_labels),
    by = "subject_id"
  )
ibdome_cd_metadata$consensus_label <- factor(ibdome_cd_metadata$consensus_label,
  levels = c(0, 1),
  labels = c("C1", "C2")
)

ibdome_uc_idx <- ibdome_uc_labels$subject_id
ibdome_uc_metadata <- ibdome_metadata %>% filter(subject_id %in% ibdome_uc_idx)
ibdome_uc_metadata <- ibdome_uc_metadata %>%
  inner_join(ibdome_uc_labels %>% select(subject_id, consensus_labels),
    by = "subject_id"
  )
ibdome_uc_metadata$consensus_label <- factor(ibdome_uc_metadata$consensus_label,
  levels = c(0, 1),
  labels = c("C1", "C2")
)

# load proteomics data of these patients
ibdome_proteomics <- read.csv("data/ibdome/preprocessed/not_standardized.csv")

ibdome_cd_proteomics <- ibdome_proteomics %>%
  filter(subject_id %in% ibdome_cd_idx)
ibdome_uc_proteomics <- ibdome_proteomics %>%
  filter(subject_id %in% ibdome_uc_idx)


for (disease in c("CD", "UC")) {
  if (disease == "CD") {
    subset_metadata <- ibdome_cd_metadata
    subset_proteomics <- ibdome_cd_proteomics
  } else if (disease == "UC") {
    subset_metadata <- ibdome_uc_metadata
    subset_proteomics <- ibdome_uc_proteomics
  }

  for (lab in c("C1", "C2")) {
    cat(lab, "AGE:")
    cluster_df <- subset_metadata[subset_metadata$consensus_label == lab, ]
    age_mean <- mean(cluster_df$age, na.rm = TRUE)
    age_sd <- sd(cluster_df$age, na.rm = TRUE)
    cat("Mean: ", age_mean, ",   SD: ", age_sd, "\n")
  }

  # Computing p-values for clinical variables between discovered subtypes
  tab1 <- CreateTableOne(
    vars = c(clinical_vars, preexisting_conditions, riskfactors, steroid),
    strata = "consensus_label",
    data = subset_metadata,
    test = TRUE
  )
  small_count_vars <- c(
    "preexisting_diabetes_mellitus",
    "preexisting_coronary_heart_disease",
    "preexisting_arterial_hypertension",
    "preexisting_autoimmune_disease",
    "preexisting_osteoporosis",
    "preexisting_malignant_tumor",
    "preexisting_depression",
    "riskfactor_pedigree"
  )

  # save clinical variable summary table
  clinical_summary <- print(tab1,
    exact = small_count_vars,
    nonnormal = c("age"),
    addOverall = TRUE,
    showAllLevels = TRUE,
    noSpaces = TRUE,
    quote = FALSE,
    missing = TRUE,
    printToggle = FALSE
  )

  clinical_summary <- as.data.frame(clinical_summary)

  write.csv(clinical_summary,
    paste0(
      "outputs/r_results/ibdome_",
      disease,
      "_clinical_summary.csv"
    ),
    row.names = TRUE
  )

  writexl::write_xlsx(
    clinical_summary,
    paste0(
      "outputs/r_results/ibdome_",
      disease,
      "_clinical_summary.xlsx"
    )
  )

  # DEA using Limma

  # align matrix
  subset_proteomics <- subset_proteomics[match(
    subset_proteomics$subject_id,
    subset_metadata$subject_id
  ), ]
  proteins_only <- subset(subset_proteomics, select = -subject_id)

  proteins_only <- t(as.matrix(proteins_only))

  # one intercept per subtype (no intercept model - cleaner contrasts)
  subtype <- subset_metadata$consensus_label

  design <- model.matrix(~ 0 + subtype)
  colnames(design) <- levels(subtype)

  # fit LM
  fit <- lmFit(proteins_only, design)

  # define contrasts
  contrasts_mat <- makeContrasts(
    # pairwise
    C1_vs_C2 = C1 - C2,
    levels = design
  )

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
    paste0(
      "outputs/r_results/ibdome_",
      disease,
      "_limma.csv"
    ),
    row.names = FALSE
  )

  writexl::write_xlsx(
    all_results,
    paste0(
      "outputs/r_results/ibdome_",
      disease,
      "_limma.xlsx"
    )
  )

  # Global decision table: +1 = up, -1 = down, 0 = ns
  decisions <- decideTests(fit2,
    method = "global",
    adjust.method = "BH",
    p.value = 0.05
  )
  summary(decisions)
}
print("IBDome DEA completed successfully.")
