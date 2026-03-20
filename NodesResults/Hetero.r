# ============================================================
#  San Ramon – Mixed model sensitivity + variance distributions
#   Homoskedastic vs Heteroskedastic residuals by TierCase
#  - Uses: nlme::lme + varIdent
#  - Input: roof_drift_long.csv exported from Python
#  - Outputs: tables + multiple PDF figures into /R_outputs
# ============================================================

rm(list = ls())

# -----------------------------
# 0) Packages
# -----------------------------
pkgs <- c("nlme", "dplyr", "readr", "stringr", "broom", "tidyr", "ggplot2")
to_install <- pkgs[!sapply(pkgs, requireNamespace, quietly = TRUE)]
if (length(to_install) > 0) install.packages(to_install)
invisible(lapply(pkgs, library, character.only = TRUE))

# -----------------------------
# 1) Paths (EDIT THIS)
# -----------------------------
data_dir <- "C:\\Users\\nmb\\Dropbox\\UANDES EC\\San Ramon v3\\NodesResults\\Stats"
csv_file <- file.path(data_dir, "roof_drift_long.csv")

out_dir <- file.path(data_dir, "R_outputs")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# -----------------------------
# 2) Load data
# -----------------------------
df <- readr::read_csv(csv_file, show_col_types = FALSE)

stopifnot(all(c("TierCase","station","run_key","log_edp") %in% names(df)))

df <- df %>%
  mutate(
    TierCase = as.factor(TierCase),
    station  = as.factor(station),
    run_key  = as.factor(run_key)
  )

ref_level <- "4D"
if (!(ref_level %in% levels(df$TierCase))) stop("Reference TierCase 4D not found in data.")
df$TierCase <- relevel(df$TierCase, ref = ref_level)

# -----------------------------
# 3) Fit models (REML)
# -----------------------------
fit_homo <- nlme::lme(
  fixed  = log_edp ~ TierCase + station,
  random = ~ 1 | run_key,
  data   = df,
  method = "REML"
)

fit_hetero_tc <- nlme::lme(
  fixed   = log_edp ~ TierCase + station,
  random  = ~ 1 | run_key,
  weights = nlme::varIdent(form = ~ 1 | TierCase),
  data    = df,
  method  = "REML"
)

# -----------------------------
# 4) Compare models (ML for LRT)
# -----------------------------
fit_homo_ML      <- update(fit_homo, method = "ML")
fit_hetero_tc_ML <- update(fit_hetero_tc, method = "ML")

cmp <- anova(fit_homo_ML, fit_hetero_tc_ML)
print(cmp)
write.csv(as.data.frame(cmp),
          file.path(out_dir, "model_compare_homo_vs_heteroTierCase.csv"),
          row.names = FALSE)

aic_tab <- data.frame(
  model = c("homo", "hetero_TierCase"),
  AIC = c(AIC(fit_homo_ML), AIC(fit_hetero_tc_ML)),
  BIC = c(BIC(fit_homo_ML), BIC(fit_hetero_tc_ML))
)
print(aic_tab)
write.csv(aic_tab, file.path(out_dir, "AIC_BIC.csv"), row.names = FALSE)

# -----------------------------
# 5) Extract TierCase deltas vs 4D
# -----------------------------
extract_delta <- function(fit_obj, prefix = "TierCase") {
  tt <- summary(fit_obj)$tTable
  rn <- rownames(tt)
  keep <- grepl(paste0("^", prefix), rn)
  out <- as.data.frame(tt[keep, , drop = FALSE])
  out$TierCase <- stringr::str_replace(rn[keep], paste0("^", prefix), "")
  out %>%
    transmute(
      TierCase = TierCase,
      Delta_mu_hat = Value,         # mu_TierCase - mu_4D (log scale)
      SE = Std.Error,
      t = `t-value`,
      p = `p-value`,
      ratio_median = exp(Delta_mu_hat)
    ) %>%
    arrange(TierCase)
}

tab_homo  <- extract_delta(fit_homo)
tab_heter <- extract_delta(fit_hetero_tc)

write.csv(tab_homo,  file.path(out_dir, "tab_delta_homo.csv"), row.names = FALSE)
write.csv(tab_heter, file.path(out_dir, "tab_delta_heteroTierCase.csv"), row.names = FALSE)

print(tab_homo)
print(tab_heter)

# Side-by-side comparison table
tab_compare <- bind_rows(
  tab_homo  %>% mutate(ModelType = "Homoskedastic"),
  tab_heter %>% mutate(ModelType = "Hetero: varIdent(TierCase)")
) %>%
  select(ModelType, TierCase, Delta_mu_hat, SE, t, p, ratio_median) %>%
  arrange(TierCase, ModelType)

write.csv(tab_compare, file.path(out_dir, "tab_compare_homo_vs_hetero.csv"), row.names = FALSE)

# -----------------------------
# 6) Extract varIdent SD multipliers
# -----------------------------
vs <- fit_hetero_tc_ML$modelStruct$varStruct
w_vec <- coef(vs, unconstrained = FALSE)  # named vector for non-reference levels

w <- tibble(
  TierCase = names(w_vec),
  sd_multiplier = as.numeric(w_vec)
)

# Add missing TierCases (reference level not listed)
all_tc <- sort(unique(df$TierCase))
w <- w %>%
  right_join(tibble(TierCase = all_tc), by = "TierCase") %>%
  mutate(sd_multiplier = ifelse(is.na(sd_multiplier), 1.0, sd_multiplier)) %>%
  arrange(TierCase)

print(w)
write.csv(w, file.path(out_dir, "resid_sd_multipliers_by_TierCase.csv"), row.names = FALSE)

# -----------------------------
# 7) Variance components table
# -----------------------------
# Run variance (random intercept)
sigma2_run <- as.numeric(VarCorr(fit_hetero_tc_ML)[1, "Variance"])

# Base residual variance (reference stratum of varIdent)
sigma_eps_base <- fit_hetero_tc_ML$sigma
sigma2_eps_base <- sigma_eps_base^2

tab_var <- w %>%
  mutate(
    sigma2_run = sigma2_run,
    sigma2_eps = sigma2_eps_base * sd_multiplier^2,
    sigma2_total = sigma2_run + sigma2_eps,
    sd_eps = sqrt(sigma2_eps)
  )

ref_tc <- "4D"
ref_sigma2_eps <- tab_var$sigma2_eps[tab_var$TierCase == ref_tc]
if (length(ref_sigma2_eps) != 1) stop("Reference TierCase 4D not found for ratios.")

tab_var <- tab_var %>%
  mutate(
    eps_var_ratio_vs_4D = sigma2_eps / ref_sigma2_eps,
    eps_sd_ratio_vs_4D  = sd_eps / sqrt(ref_sigma2_eps)
  )

write.csv(tab_var, file.path(out_dir, "variance_components_by_TierCase.csv"), row.names = FALSE)

# Ensure plotting order
tab_var$TierCase <- factor(tab_var$TierCase, levels = all_tc)
df$TierCase <- factor(df$TierCase, levels = all_tc)

# -----------------------------
# 8) Residuals for distribution plots
# -----------------------------
df$resid_raw  <- residuals(fit_hetero_tc_ML, type = "response")
df$resid_norm <- residuals(fit_hetero_tc_ML, type = "normalized")

# -----------------------------
# 9) PDF: stacked variance bars (run + residual)
# -----------------------------
tab_long <- tab_var %>%
  select(TierCase, sigma2_run, sigma2_eps) %>%
  tidyr::pivot_longer(cols = c(sigma2_run, sigma2_eps),
                      names_to = "component", values_to = "variance") %>%
  mutate(component = recode(component,
                            sigma2_run = "Run (random intercept)",
                            sigma2_eps = "Residual"))

pdf(file.path(out_dir, "variance_components_by_TierCase.pdf"), width = 10, height = 4)
print(
  ggplot(tab_long, aes(x = TierCase, y = variance, fill = component)) +
    geom_col() +
    labs(x = "TierCase", y = "Variance (log scale units^2)", fill = "") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
)
dev.off()

# PDF: residual SD by TierCase
pdf(file.path(out_dir, "residual_sd_by_TierCase.pdf"), width = 10, height = 4)
print(
  ggplot(tab_var, aes(x = TierCase, y = sd_eps)) +
    geom_col() +
    labs(x = "TierCase", y = "Residual SD (log scale units)") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
)
dev.off()

# PDF: residual variance ratio vs 4D
pdf(file.path(out_dir, "residual_var_ratio_vs_ref.pdf"), width = 10, height = 4)
print(
  ggplot(tab_var, aes(x = TierCase, y = eps_var_ratio_vs_4D)) +
    geom_col() +
    geom_hline(yintercept = 1.0, linetype = 2) +
    labs(x = "TierCase", y = "Residual variance ratio vs 4D") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
)
dev.off()

# -----------------------------
# 10) PDF: residual distributions (violin + box)
# -----------------------------
pdf(file.path(out_dir, "residual_distributions_by_TierCase.pdf"), width = 11, height = 4)
print(
  ggplot(df, aes(x = TierCase, y = resid_norm)) +
    geom_violin(fill = "grey80", color = "grey40", scale = "width") +
    geom_boxplot(width = 0.12, outlier.size = 0.4, fill = "white") +
    geom_hline(yintercept = 0, linetype = 2) +
    labs(x = "TierCase", y = "Normalized residual",
         title = "Residual distributions by TierCase (normalized)") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
)
dev.off()

# -----------------------------
# 11) PDF: residual densities (faceted)
# -----------------------------
pdf(file.path(out_dir, "density_residuals_by_TierCase.pdf"), width = 11, height = 7)
print(
  ggplot(df, aes(x = resid_norm)) +
    geom_density(fill = "grey75", color = "grey40", adjust = 1.1) +
    geom_vline(xintercept = 0, linetype = 2) +
    facet_wrap(~ TierCase, ncol = 4, scales = "free_y") +
    labs(x = "Normalized residual", y = "Density",
         title = "Residual densities by TierCase (normalized)") +
    theme_minimal(base_size = 12)
)
dev.off()

# -----------------------------
# 12) PDF: residual histograms (faceted)
# -----------------------------
pdf(file.path(out_dir, "hist_residuals_by_TierCase.pdf"), width = 11, height = 7)
print(
  ggplot(df, aes(x = resid_norm)) +
    geom_histogram(bins = 30, fill = "grey75", color = "grey40") +
    geom_vline(xintercept = 0, linetype = 2) +
    facet_wrap(~ TierCase, ncol = 4, scales = "free_y") +
    labs(x = "Normalized residual", y = "Count",
         title = "Residual histograms by TierCase (normalized)") +
    theme_minimal(base_size = 12)
)
dev.off()

# -----------------------------
# 13) PDF: distribution of model-implied residual variances across TierCases
# -----------------------------
pdf(file.path(out_dir, "density_model_implied_residual_variance.pdf"), width = 7, height = 4)
print(
  ggplot(tab_var, aes(x = sigma2_eps)) +
    geom_histogram(aes(y = after_stat(density)), bins = 10,
                   fill = "grey75", color = "grey40") +
    geom_density(color = "grey40", adjust = 1.2) +
    geom_vline(xintercept = tab_var$sigma2_eps[tab_var$TierCase == "4D"], linetype = 2) +
    labs(x = expression(sigma[epsilon]^2~"(model-implied)"),
         y = "Density",
         title = "Distribution of model-implied residual variances across TierCases") +
    theme_minimal(base_size = 12)
)
dev.off()

# -----------------------------
# 14) PDF: distribution of model-implied total variances across TierCases
# -----------------------------
pdf(file.path(out_dir, "density_model_implied_total_variance.pdf"), width = 7, height = 4)
print(
  ggplot(tab_var, aes(x = sigma2_total)) +
    geom_histogram(aes(y = after_stat(density)), bins = 10,
                   fill = "grey75", color = "grey40") +
    geom_density(color = "grey40", adjust = 1.2) +
    geom_vline(xintercept = tab_var$sigma2_total[tab_var$TierCase == "4D"], linetype = 2) +
    labs(x = expression(sigma[run]^2 + sigma[epsilon]^2),
         y = "Density",
         title = "Distribution of model-implied total variance across TierCases") +
    theme_minimal(base_size = 12)
)
dev.off()

# Distribution of "across-model" residual variance per run
wide_res <- df %>%
  select(run_key, TierCase, resid_norm) %>%
  tidyr::pivot_wider(names_from = TierCase, values_from = resid_norm)

run_var_across_models <- wide_res %>%
  mutate(var_across_models = apply(select(., -run_key), 1, var, na.rm = TRUE)) %>%
  select(run_key, var_across_models) %>%
  filter(is.finite(var_across_models))

pdf(file.path(out_dir, "hist_run_variance_across_models.pdf"), width = 7, height = 4)
print(
  ggplot(run_var_across_models, aes(x = var_across_models)) +
    geom_histogram(bins = 15, fill = "grey75", color = "grey40") +
    labs(x = "Variance of normalized residuals across TierCases (per run)",
         y = "Count",
         title = "Distribution of across-model variance per run") +
    theme_minimal(base_size = 12)
)
dev.off()

pdf(file.path(out_dir, "pdf_run_variance_across_models.pdf"), width = 7, height = 4)
print(
  ggplot(run_var_across_models, aes(x = var_across_models)) +
    geom_density(fill = "grey75", color = "grey40", adjust = 1.1) +
    labs(x = "Variance of normalized residuals across TierCases (per run)",
         y = "Density",
         title = "PDF of across-model variance per run") +
    theme_minimal(base_size = 12)
)
dev.off()


# -----------------------------
# 16) Optional: paired residual differences vs 4D (violin)
# -----------------------------
ref_tc <- "4D"

df$resid <- df$resid_norm

wide_res <- df %>%
  select(run_key, TierCase, resid) %>%
  tidyr::pivot_wider(names_from = TierCase, values_from = resid)

stopifnot(ref_tc %in% names(wide_res))

tc_cols <- setdiff(names(wide_res), c("run_key", ref_tc))

long_pair <- wide_res %>%
  tidyr::pivot_longer(cols = all_of(tc_cols),
                      names_to = "TierCase",
                      values_to = "resid_other") %>%
  mutate(delta_resid = resid_other - .data[[ref_tc]])

pdf(file.path(out_dir, "paired_residual_differences_vs_4D.pdf"), width = 11, height = 4)
print(
  ggplot(long_pair, aes(x = TierCase, y = delta_resid)) +
    geom_violin(fill = "grey80", color = "grey40", scale = "width") +
    geom_boxplot(width = 0.12, outlier.size = 0.4, fill = "white") +
    geom_hline(yintercept = 0, linetype = 2) +
    labs(x = "TierCase", y = "Normalized residual difference vs 4D",
         title = "Paired residual differences (same run)") +
    theme_minimal(base_size = 12) +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
)
dev.off()

cat("\nAll done. Outputs in:", out_dir, "\n")


tt <- summary(fit_hetero_tc)$tTable

# Keep TierCase contrasts (exclude intercept and station)
rn <- rownames(tt)
keep <- grepl("^TierCase", rn)

tab <- data.frame(
  term = rn[keep],
  Delta_mu_hat = tt[keep, "Value"],
  SE = tt[keep, "Std.Error"],
  t = tt[keep, "t-value"],
  p = tt[keep, "p-value"],
  row.names = NULL
)

tab$TierCase <- sub("^TierCase", "", tab$term)
tab$ratio_median <- exp(tab$Delta_mu_hat)

# Multiplicity correction across the 15 tests (vs 4D)
tab$p_holm <- p.adjust(tab$p, method = "holm")
tab$p_bonf <- p.adjust(tab$p, method = "bonferroni")

tab <- tab[order(tab$TierCase), ]
print(tab)

write.csv(tab, file.path(out_dir, "sig_vs_4D_heteroTierCase.csv"), row.names = FALSE)

if (!requireNamespace("emmeans", quietly = TRUE)) install.packages("emmeans")
library(emmeans)

# Estimated marginal means for TierCase (averaging over station)
emm <- emmeans(fit_hetero_tc, ~ TierCase)

# All pairwise differences with Tukey adjustment
pairs_all <- pairs(emm, adjust = "tukey")
print(pairs_all)

pairs_df <- as.data.frame(pairs_all)
write.csv(pairs_df, file.path(out_dir, "pairwise_TierCase_hetero_tukey.csv"), row.names = FALSE)

# If you only want comparisons vs 4D with Tukey adjustment:
pairs_vs_ref <- contrast(emm, method = "trt.vs.ctrl", ref = which(levels(df$TierCase) == "4D"), adjust = "tukey")
pairs_vs_ref_df <- as.data.frame(pairs_vs_ref)
write.csv(pairs_vs_ref_df, file.path(out_dir, "vs4D_TierCase_hetero_tukey.csv"), row.names = FALSE)

# sigma^2_run
sigma2_run <- as.numeric(VarCorr(fit_hetero_tc_ML)[1, "Variance"])

tab_var <- tab_var %>%
  mutate(
    R_eps_vs_run = sigma2_eps / sigma2_run,
    sd_ratio = sqrt(R_eps_vs_run)
  )

tab_var %>%
  select(TierCase, sigma2_eps, sigma2_run, R_eps_vs_run, sd_ratio)

pdf(file.path(out_dir, "residual_vs_aleatory_ratio.pdf"), width = 10, height = 4)

ggplot(tab_var, aes(x = TierCase, y = R_eps_vs_run)) +
  geom_col(fill = "grey70") +
  geom_hline(yintercept = 1.0, linetype = 2, color = "red") +
  geom_hline(yintercept = 0.25, linetype = 3) +
  scale_y_log10() +
  labs(
    x = "TierCase",
    y = expression(sigma[epsilon]^2 / sigma[run]^2),
    title = "Relative magnitude of model-induced vs aleatory variability"
  ) +
  theme_minimal(base_size = 12) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

dev.off()
