args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: Rscript gold_barbell_cross_validation.R <input_mc_csv> <output_summary_txt>")
}

input_csv <- args[1]
output_txt <- args[2]

path_df <- read.csv(input_csv)
n_paths <- nrow(path_df)

t_res <- t.test(path_df$barbell_outperf_pctp, mu = 0)
mean_outperf <- mean(path_df$barbell_outperf_pctp)
t_stat <- unname(t_res$statistic)
p_val <- t_res$p.value

fit <- lm(
  barbell_outperf_pctp ~ tips_shock + cyber_threat_idx + lp_liquidity_crunch + phys_supply_bottleneck,
  data = path_df
)

sink(output_txt)
cat("=== R Cross-Validation: AI Cyber Gold Decoupling & Barbell Strategy ===\n")
cat(sprintf(
  "Paths: %d | Mean Barbell Outperformance: %+.4f%%p | t-stat: %.4f | p-value: %.3e\n\n",
  n_paths, mean_outperf, t_stat, p_val
))
print(summary(fit))
sink()

cat(sprintf("[R CROSS-VALIDATION COMPLETE] Saved -> %s\n", output_txt))
