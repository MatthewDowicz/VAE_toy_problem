# model_a_regularization_check

Model A at stronger regularization than the shared ablation value

| run | status | α RMSE | Bayes α RMSE | oracle gap (RMS) | low-S/N α RMSE | post. disp. | post. disp. low S/N | post. W1 | post. manifold | coverage 90% | std / exact | prior W1 | prior outside | KL total | late drift |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| variable_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=1 | completed | 0.0802 | 0.0646 | 0.0499 | 0.1440 | 1.013 | 1.096 | 0.0075 | 0.0553 | 0.682 | 0.84 | 0.0248 | 0.112 | 6.47 | +1.4% |
| variable_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=10 | completed | 0.0699 | 0.0646 | 0.0276 | 0.1206 | 0.988 | 1.036 | 0.0042 | 0.0092 | 0.904 | 2.50 | 0.0078 | 0.030 | 1.32 | +0.1% |
| variable_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=100 | completed | 0.2873 | 0.0646 | 0.2805 | 0.2902 | 0.001 | 0.001 | 0.2498 | 0.0041 | 0.001 | 0.01 | 0.2498 | 0.000 | 0.00 | -0.0% |
| regional_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=1 | completed | 0.0813 | 0.0399 | 0.0709 | 0.1398 | 1.026 | 1.109 | 0.0082 | 0.0619 | 0.588 | 1.37 | 0.0197 | 0.097 | 7.62 | +0.1% |
| regional_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=10 | completed | 0.0700 | 0.0399 | 0.0579 | 0.1126 | 0.993 | 1.033 | 0.0040 | 0.0083 | 0.899 | 4.24 | 0.0079 | 0.035 | 1.32 | +0.3% |
| regional_snr/flux_only/seed42 beta_kl=0.0001 lambda_mmd=0.001 regularization_scale=100 | completed | 0.2873 | 0.0399 | 0.2847 | 0.2890 | 0.001 | 0.001 | 0.2498 | 0.0042 | 0.001 | 0.01 | 0.2498 | 0.000 | 0.00 | -0.0% |
