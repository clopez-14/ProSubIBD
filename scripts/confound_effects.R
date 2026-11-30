library(Maaslin2)
library(tidyverse)
library(lme4)

rds_to_df <- function(rds_file) {
  df <- readRDS(rds_file)
  prot_names <- rownames(df)
  rownames(df) <- NULL
  df <- t(df)
  df <- as.data.frame(df)
  colnames(df) <- prot_names
  return(df)
}

# Protein ~ age + sex + consensus label + dataset 
run_model <- function(prot_df, meta_df, output_folder, fixed_eff, rand_eff, reference){

    # removing rows that contain NA 
    all_df <- na.omit(cbind(meta_df, prot_df))
    cat("Maaslin2: ", nrow(all_df), "of", nrow(meta_df), "ids complete cases\n")

    fixed_rand <- c(fixed_eff, rand_eff)

    model_metadata <- all_df[, fixed_rand, drop = FALSE]
    model_feature <- all_df[, setdiff(colnames(all_df), fixed_rand), drop = FALSE]

    fit_data <- Maaslin2(
        input_data = model_feature,
        input_metadata = model_metadata,
        output = output_folder,
        fixed_effects = fixed_eff,
        random_effects = rand_eff,
        reference = reference,
        standardize = TRUE,
        plot_heatmap = FALSE,
        plot_scatter = FALSE,
        save_scatter = FALSE, # false for now
        save_models = TRUE,
        normalization="NONE",
        transform="NONE"
    )

    # getting results
    sig_path <- file.path(output_folder, "significant_results.tsv")
    sig_results <- if (file.exists(sig_path)) {
        read.delim(sig_path, stringsAsFactors = FALSE)
    } else {
        data.frame()  # Return an empty data frame if the file doesn't exist
    }

    fitted_df <- rds_to_df(file.path(output_folder, "fits", "fitted.rds"))
    resid_df <- rds_to_df(file.path(output_folder, "fits", "residuals.rds"))
    model <- readRDS(file.path(output_folder, "fits", "models.rds"))

    list(
        sig = sig_results,
        fit = fitted_df,
        resid = resid_df,
        meta = model_metadata,
        feat = model_feature,
        mod = model
    )
}

plot_prot <- function(resid_df, fitted_df, prot_test, output_folder){
    both_values <- data.frame(Fitted=fitted_df[[prot_test]], Residual=resid_df[[prot_test]])

    plot <- ggplot(both_values, aes(x = Fitted, y = Residual)) +
        geom_point() +
        geom_smooth(method = "lm", formula = y ~ x, color = "blue") +
        labs(title = paste("Residuals vs Fitted for", prot_test),
             x = "Fitted Values",
             y = "Residuals") +
        theme_minimal()
    # save plot
    ggsave(paste(output_folder, "/residuals_vs_fitted_", prot_test, ".png", sep = ""), plot = plot)

    residual_hist <- ggplot(both_values, aes(x = Residual)) +
        geom_histogram(binwidth = 0.5, fill = "blue", color = "black") +
        labs(title = paste("Histogram of Residuals for", prot_test),
             x = "Residuals",
             y = "Count") +
        theme_minimal()
    # save histogram
    ggsave(paste(output_folder, "/residuals_histogram_", prot_test, ".png", sep = ""), plot = residual_hist)
}

# logistic model per protein: consensus cluster ~ protein + age + sex + dataset + protein*sex + protein*age
# protein scaled to SD units, age centred
# main model: consensus cluster ~ protein +  sex + age + dataset
# interactions tested separately with a likelihood-ratio test 
run_protein_glms <- function(df, proteins, covariates) {
  covs <- sub("^age$", "age_c", covariates)  # rename age to age_c for centered age
  f_main <- reformulate(c("prot_x", covs), response = "consensus_labels")
  f_int <- reformulate(c("prot_x", covs, "prot_x:sex", "prot_x:age_c"), response = "consensus_labels")


  rows <- lapply(proteins, function(p){
    d <- df
    d$age_c <- d$age - mean(d$age, na.rm = TRUE)  # Center age
    d$prot_x <- as.numeric(scale(d[[p]]))  # Standardize protein



    fit_main <- glm(f_main, data = d, family = binomial)
    if (is.null(fit_main)) return (NULL)

    fit_int <- glm(f_int, data = d, family = binomial)
    lrt_p <- if (!is.null(fit_int)) {
      anova(fit_main, fit_int, test = "LRT")$`Pr(>Chi)`[2]
    } else {
      NA
    }

    coeffs <- as.numeric(summary(fit_main)$coefficients["prot_x", ])
    conf_int <- as.numeric(confint.default(fit_main)["prot_x", ]) # Wald confidence intervals
    data.frame(
      protein = p,
      log_or_per_sd = coeffs[1],  # log odds ratio per SD increase in protein
      se = coeffs[2], z_value = coeffs[3], p_value = coeffs[4],
      or_low = exp(conf_int[1]), or_high = exp(conf_int[2]),
      interaction_lrt_p = lrt_p,
      n = nobs(fit_main), 
      row.names = NULL
    )
  })
  res <- bind_rows(rows)
  if (nrow(res) > 0){
    res <- res %>%
      mutate(adj_p_value = p.adjust(p_value, method = "BH"),
            interaction_adj_p = p.adjust(interaction_lrt_p, method = "BH"))
  }

  res
}

as_prot_df <- function(x) {
  out <- x %>%
    select(-subject_id)
  rownames(out) <- x$subject_id
  return(out)
}

# logistic models: consensus cluster ~ protein + age + sex + dataset + protein*sex + protein*age
make_model_df <- function(filtered, metadata, covariates) {
  all_df <- cbind(metadata[, c("consensus_labels", covariates), drop = FALSE],
                  filtered %>% select(-subject_id))
  all_df <- na.omit(all_df)
  cat("Number of complete cases for logistic models:", nrow(all_df), "of", nrow(metadata), "\n")
  return(all_df)
}

for (dataset in c("ibdome", "ukb")){
  cat("Processing dataset:", dataset, "\n")

  data_dir <- paste0("data/", dataset, "/preprocessed/cd")
  if (dataset == "ibdome") {
    proteomics <- read.csv(file.path(data_dir, "combat_corrected.csv"))
  } else if (dataset == "ukb") {
    proteomics <- read.csv(file.path(data_dir, "pre_combat.csv")) # no combat correction for UKB
  }
  metadata <- read.csv(file.path(data_dir, "metadata.csv"))


  results_dir <- paste0("outputs/model_results/seed_1/", dataset, "/", dataset, "_CD")
  labels <- read.csv(file.path(results_dir, "model_labels.csv"))
  limma_results <- read.csv(file.path(results_dir, "r_results/significant_limma.csv"))

  # for ukb change id to subject_id for metadata and proteomics to match ibdome
  if (dataset == "ukb") {
    colnames(metadata)[colnames(metadata) == "id"] <- "subject_id"
    colnames(proteomics)[colnames(proteomics) == "id"] <- "subject_id"
    colnames(labels)[colnames(labels) == "id"] <- "subject_id"
  }

    
  # take only id and consensus labels column
  labels <- labels[, c("subject_id", "consensus_labels")]

  metadata <- metadata %>% inner_join(labels, by = "subject_id")
  metadata$consensus_labels <- as.factor(metadata$consensus_labels)

  meta_cols <- c("sex", "age", "consensus_labels")
  
  if (dataset == "ukb") {
    # map sex 0 to female, 1 to male
    metadata$sex <- ifelse(metadata$sex == 0, "female", "male")
  }

  metadata$sex <- factor(na_if(as.character(metadata$sex), ""))

  if (dataset == "ibdome") {
    metadata <- metadata %>%
      mutate(sample_year = as.numeric(
        format(as.Date(date, format = "%Y-%m-%d"), "%Y")
      )) %>%
      mutate(birth_year = as.numeric(birth_year)) %>%
      mutate(age = sample_year - birth_year)

    meta_cols <- c(meta_cols, "dataset")
    metadata$dataset <- as.factor(metadata$dataset)
  }

  if (anyDuplicated(metadata$subject_id)) {
    stop("Duplicate subject_id in metadata")
  }
  if (anyDuplicated(proteomics$subject_id)) {
    stop("Duplicate subject_id in proteomics")
  }

  not_in_prot <- setdiff(metadata$subject_id, proteomics$subject_id)
  if (length(not_in_prot) > 0) {
    stop(paste("Some subject_id in metadata not in proteomics:", paste(not_in_prot, collapse = ", ")))
  }

  covariates <- setdiff(meta_cols, "consensus_labels")

  proteomics <- proteomics[match(metadata$subject_id, proteomics$subject_id), ]
  stopifnot(identical(metadata$subject_id, proteomics$subject_id))
  cat("Subject IDs in metadata and proteomics are aligned.\n")

  # refrence cluster for Maaslin2 (first factor level), reported explicitly for clarity
  ref_label <- levels(metadata$consensus_labels)[1]
  cat("Reference cluster for Maaslin2:", ref_label, "\n")
  ref <- c(paste0("consensus_labels,", ref_label))

  # significant limma already filtered |log FC| > 0.5 and adjusted p-value < 0.05
  # need to filter direction only
  c1_proteins <- limma_results$protein[limma_results$logFC > 0]
  c2_proteins <- limma_results$protein[limma_results$logFC < 0]

  meta_df <- metadata[, meta_cols]
  rownames(meta_df) <- metadata$subject_id

  confounder_results_dir <- file.path(results_dir, "confounder_effects")
  if (!dir.exists(confounder_results_dir)) {
    dir.create(confounder_results_dir, recursive = TRUE)
  }

  sets <- list(
    c1 = list(proteins = c1_proteins, output_dir = file.path(confounder_results_dir, "maaslin2_c1")),
    c2 = list(proteins = c2_proteins, output_dir = file.path(confounder_results_dir, "maaslin2_c2"))
  )

  for (set_name in names(sets)) {
    proteins <- sets[[set_name]]$proteins
    out_dir <- sets[[set_name]]$output_dir

    cat("\n---", set_name, "proteins (", length(proteins), ") ---\n")
    if (length(proteins) == 0) {
      cat("No significant proteins for", set_name, "cluster, skipping analysis.\n")
      next
    }

    prot_df <- proteomics %>%
      select(subject_id, all_of(proteins))

    # Maaslin2: protein ~ age + sex + consensus label + dataset
    model_results <- run_model(
      prot_df = as_prot_df(prot_df),
      meta_df = meta_df,
      output_folder = out_dir,
      fixed_eff = meta_cols,
      rand_eff = NULL,
      reference = ref
    )
    write.csv(model_results$sig, file.path(out_dir, "significant_results.csv"), row.names = FALSE)

    for (prot in proteins) plot_prot(model_results$resid, model_results$fit, prot, out_dir)

    # logistic models: consensus label ~ prtein + age + sex + dataset + protein*sex + protein*age
    all_df <- make_model_df(prot_df, metadata, covariates = meta_cols)

    cat("Outcome levels (model predicts second level):",
        paste(levels(metadata$consensus_labels), collapse = " < "), "\n")
    
    # baseline model: consensus label ~ sex + age + dataset
    base_model <- glm(reformulate(covariates, response="consensus_labels"), data = all_df, family = binomial)
    print(summary(base_model))

    # glm
    glms <- run_protein_glms(all_df, proteins, covariates)
    write.csv(glms, file.path(confounder_results_dir, paste0("logistic_models_", set_name, ".csv")), row.names = FALSE)

    # protein effect (odds ratio per SD; outcome = second level of consensus_labels)
    cat("Proteins: association with cluster, adjusted for", paste(covariates, collapse = ", "), ":\n")
    print(glms %>% arrange(adj_p_value))
  }
}

cat("\nConfounder effects analysis completed for all datasets.\n")