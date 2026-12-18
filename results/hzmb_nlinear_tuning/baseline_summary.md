# Lightweight baseline summary

All train, validation, and test anchors are used. Model selection uses validation metrics only.

## Normalized scale

| Dataset | Model | Overall MAE | Overall RMSE | Early MAE | Early RMSE | Mid MAE | Mid RMSE | Late MAE | Late RMSE | Late-Early MAE gap | Late-Early RMSE gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.016145 | 0.026138 | 0.012175 | 0.019398 | 0.020379 | 0.031897 | 0.016054 | 0.025871 | 0.003879 | 0.006473 |
| hzmb | ChannelIndependentLinear | 0.016145 | 0.026138 | 0.012175 | 0.019398 | 0.020379 | 0.031897 | 0.016054 | 0.025871 | 0.003879 | 0.006473 |
| hzmb | ChannelIndependentNLinear | 0.011891 | 0.018057 | 0.011647 | 0.016942 | 0.012143 | 0.019205 | 0.011893 | 0.018001 | 0.000245 | 0.001059 |

## Physical scale

| Dataset | Model | Overall MAE | Overall RMSE | Early MAE | Early RMSE | Mid MAE | Mid RMSE | Late MAE | Late RMSE | Late-Early MAE gap | Late-Early RMSE gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.216900 | 0.358644 | 0.153360 | 0.240605 | 0.249746 | 0.401503 | 0.250434 | 0.412249 | 0.097073 | 0.171644 |
| hzmb | ChannelIndependentLinear | 0.216900 | 0.358644 | 0.153360 | 0.240605 | 0.249746 | 0.401503 | 0.250434 | 0.412249 | 0.097073 | 0.171644 |
| hzmb | ChannelIndependentNLinear | 0.155524 | 0.234657 | 0.151278 | 0.218800 | 0.140704 | 0.225595 | 0.174810 | 0.258382 | 0.023532 | 0.039582 |

## Horizon decay (overall)

| Dataset | Model | Norm short MAE | Norm long MAE | Physical short MAE | Physical long MAE |
|---|---|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.006052 | 0.026237 | 0.081178 | 0.352745 |
| hzmb | ChannelIndependentLinear | 0.006052 | 0.026237 | 0.081178 | 0.352745 |
| hzmb | ChannelIndependentNLinear | 0.003188 | 0.020803 | 0.042309 | 0.271418 |

## Linear pilot fitting

| Dataset | Train used | Train available | Val used | Epochs | Best val MAE |
|---|---|---:|---:|---:|---:|
| hzmb | 1781 | 1781 | 243 | 8 | 0.054770 |
| hzmb | 1781 | 1781 | 243 | 50 | 0.051254 |

Configuration: batch size `128`, max train anchors `0`, max validation anchors `0`, learning rate `0.001`, seed `20261213`.
