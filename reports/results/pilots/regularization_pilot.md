# regularization_pilot

KL and MMD strength, scaled together

| run | status | epochs | α RMSE | Bayes α RMSE | oracle gap (RMS) | low-S/N α RMSE | flux RMSE | post. disp. | post. disp. low S/N | post. W1 | post. manifold | coverage 90% | std / exact | prior disp. | prior W1 | prior outside | response gain | IVAR log RMSE | KL total | min latent std |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| regional_snr/weighted_input/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=0.1 | completed | 30 | 0.0444 | 0.0399 | 0.0193 | 0.1102 | 0.0135 | 0.978 | 0.924 | 0.0082 | 0.0029 | 0.671 | 0.67 | 0.932 | 0.0362 | 0.053 | 1.03 |  | 3.07 | 0.0019 |
| regional_snr/weighted_input/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=0.245 | completed | 30 | 0.0463 | 0.0399 | 0.0234 | 0.1164 | 0.0141 | 0.995 | 0.900 | 0.0035 | 0.0030 | 0.808 | 1.04 | 0.945 | 0.0219 | 0.027 | 0.97 |  | 2.59 | 0.0061 |
| regional_snr/weighted_input/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=1 | completed | 30 | 0.0541 | 0.0399 | 0.0365 | 0.1416 | 0.0163 | 0.987 | 0.885 | 0.0040 | 0.0030 | 0.962 | 2.00 | 0.968 | 0.0143 | 0.002 | 0.84 |  | 1.91 | 0.0156 |
| regional_snr/weighted_input/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=10 | completed | 30 | 0.1122 | 0.0399 | 0.1051 | 0.2499 | 0.0335 | 0.926 | 0.888 | 0.0187 | 0.0039 | 0.915 | 5.42 | 0.910 | 0.0245 | 0.000 | 0.40 |  | 0.96 | 0.0718 |
| clean/flux_only/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=0.1 | completed | 30 | 0.0021 |  |  |  | 0.0008 | 0.989 |  | 0.0039 | 0.0005 | 1.000 |  | 0.972 | 0.0390 | 0.073 |  |  | 3.62 | 0.0246 |
| clean/flux_only/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=0.245 | completed | 30 | 0.0027 |  |  |  | 0.0009 | 0.989 |  | 0.0040 | 0.0005 | 1.000 |  | 0.946 | 0.0224 | 0.033 |  |  | 3.07 | 0.0335 |
| clean/flux_only/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=1 | completed | 30 | 0.0068 |  |  |  | 0.0022 | 1.000 |  | 0.0089 | 0.0009 | 0.988 |  | 0.992 | 0.0108 | 0.003 |  |  | 2.35 | 0.0618 |
| clean/flux_only/seed42 beta_kl=0.0001 epochs=30 lambda_mmd=0.001 regularization_scale=10 | completed | 30 | 0.0208 |  |  |  | 0.0062 | 0.984 |  | 0.0065 | 0.0010 | 0.948 |  | 0.961 | 0.0126 | 0.000 |  |  | 1.30 | 0.1968 |
