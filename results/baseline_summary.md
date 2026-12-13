# Lightweight baseline summary

All test anchors are evaluated. The linear pilot uses a deterministic, evenly spaced subset of training/validation anchors to keep the end-to-end CPU check lightweight; actual counts are reported below.

## Normalized scale

| Dataset | Model | Overall MAE | Overall RMSE | Early MAE | Early RMSE | Mid MAE | Mid RMSE | Late MAE | Late RMSE | Late-Early MAE gap | Late-Early RMSE gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.016145 | 0.026138 | 0.012175 | 0.019398 | 0.020379 | 0.031897 | 0.016054 | 0.025871 | 0.003879 | 0.006473 |
| hzmb | ChannelIndependentLinear | 0.040090 | 0.050109 | 0.024369 | 0.029854 | 0.047086 | 0.055923 | 0.049518 | 0.059891 | 0.025149 | 0.030036 |
| evoxxltraffic | LastValidBaseline | 1.161300 | 2.801687 | 1.228596 | 3.658496 | 1.028467 | 2.101969 | 1.226837 | 2.396974 | -0.001759 | -1.261523 |
| evoxxltraffic | ChannelIndependentLinear | 0.598351 | 1.792320 | 0.628246 | 2.345882 | 0.524891 | 1.460946 | 0.641916 | 1.414110 | 0.013670 | -0.931773 |
| london_smart_meters | LastValidBaseline | 0.924844 | 1.466678 | 0.879460 | 1.454639 | 0.932190 | 1.458740 | 0.962903 | 1.486450 | 0.083443 | 0.031812 |
| london_smart_meters | ChannelIndependentLinear | 0.784976 | 1.270907 | 0.755535 | 1.276698 | 0.781200 | 1.256442 | 0.818198 | 1.279443 | 0.062662 | 0.002745 |
| uci_electricity | LastValidBaseline | 0.957094 | 1.543546 | 0.914769 | 1.199855 | 0.883035 | 1.205372 | 1.073479 | 2.062773 | 0.158710 | 0.862918 |
| uci_electricity | ChannelIndependentLinear | 0.528085 | 0.947878 | 0.405717 | 0.525197 | 0.529114 | 0.734587 | 0.649423 | 1.371119 | 0.243705 | 0.845922 |
| usgs_nhdplus | LastValidBaseline | 0.550543 | 1.042816 | 0.533127 | 0.955644 | 0.561620 | 1.153272 | 0.557972 | 1.014889 | 0.024844 | 0.059245 |
| usgs_nhdplus | ChannelIndependentLinear | 0.536253 | 1.014101 | 0.516153 | 0.925888 | 0.549261 | 1.127400 | 0.544603 | 0.983672 | 0.028450 | 0.057784 |

## Physical scale

| Dataset | Model | Overall MAE | Overall RMSE | Early MAE | Early RMSE | Mid MAE | Mid RMSE | Late MAE | Late RMSE | Late-Early MAE gap | Late-Early RMSE gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.216900 | 0.358644 | 0.153360 | 0.240605 | 0.249746 | 0.401503 | 0.250434 | 0.412249 | 0.097073 | 0.171644 |
| hzmb | ChannelIndependentLinear | 0.592447 | 0.872138 | 0.323783 | 0.398740 | 0.596846 | 0.737665 | 0.868958 | 1.267504 | 0.545176 | 0.868764 |
| evoxxltraffic | LastValidBaseline | 41.485196 | 80.228699 | 58.437549 | 101.766125 | 28.599504 | 54.707502 | 37.418533 | 77.205421 | -21.019016 | -24.560703 |
| evoxxltraffic | ChannelIndependentLinear | 19.136222 | 39.769610 | 26.858534 | 49.577922 | 12.869012 | 26.332241 | 17.681119 | 39.918773 | -9.177414 | -9.659150 |
| london_smart_meters | LastValidBaseline | 0.330512 | 0.607361 | 0.310370 | 0.618678 | 0.294881 | 0.533879 | 0.386268 | 0.662426 | 0.075898 | 0.043749 |
| london_smart_meters | ChannelIndependentLinear | 0.279400 | 0.513869 | 0.264304 | 0.517748 | 0.248775 | 0.458073 | 0.325105 | 0.560581 | 0.060801 | 0.042832 |
| uci_electricity | LastValidBaseline | 285.170447 | 1106.118988 | 415.464286 | 1660.509864 | 296.923504 | 764.749920 | 143.123550 | 573.028966 | -272.340736 | -1087.480897 |
| uci_electricity | ChannelIndependentLinear | 127.363936 | 502.499373 | 166.940836 | 648.797829 | 113.603330 | 277.958514 | 101.547643 | 509.232069 | -65.393193 | -139.565761 |
| usgs_nhdplus | LastValidBaseline | 1251.311808 | 3968.239089 | 1752.156195 | 4934.465606 | 1270.248211 | 4398.447348 | 700.202834 | 1734.197257 | -1051.953361 | -3200.268349 |
| usgs_nhdplus | ChannelIndependentLinear | 1205.530716 | 3795.130407 | 1682.562903 | 4717.909281 | 1224.119506 | 4205.052957 | 680.071031 | 1666.299938 | -1002.491872 | -3051.609343 |

## Horizon decay (overall)

| Dataset | Model | Norm short MAE | Norm long MAE | Physical short MAE | Physical long MAE |
|---|---|---:|---:|---:|---:|
| hzmb | LastValidBaseline | 0.006052 | 0.026237 | 0.081178 | 0.352745 |
| hzmb | ChannelIndependentLinear | 0.034185 | 0.043099 | 0.513786 | 0.625209 |
| evoxxltraffic | LastValidBaseline | 0.983806 | 0.886252 | 34.852019 | 30.813540 |
| evoxxltraffic | ChannelIndependentLinear | 0.544644 | 0.566973 | 17.335999 | 17.962366 |
| london_smart_meters | LastValidBaseline | 0.871852 | 0.865747 | 0.310135 | 0.309315 |
| london_smart_meters | ChannelIndependentLinear | 0.749307 | 0.767550 | 0.265099 | 0.273167 |
| uci_electricity | LastValidBaseline | 0.805270 | 0.755054 | 235.715784 | 215.586512 |
| uci_electricity | ChannelIndependentLinear | 0.478163 | 0.501662 | 113.927692 | 122.563703 |
| usgs_nhdplus | LastValidBaseline | 0.441771 | 0.626111 | 951.409657 | 1456.080610 |
| usgs_nhdplus | ChannelIndependentLinear | 0.434317 | 0.603656 | 925.644404 | 1386.280181 |

## Linear pilot fitting

| Dataset | Train used | Train available | Val used | Epochs | Best val MAE |
|---|---|---:|---:|---:|---:|
| hzmb | 1024 | 1781 | 243 | 2 | 0.061213 |
| evoxxltraffic | 1024 | 30485 | 512 | 2 | 0.597258 |
| london_smart_meters | 1024 | 13713 | 512 | 2 | 0.562462 |
| uci_electricity | 1024 | 24353 | 512 | 2 | 0.569200 |
| usgs_nhdplus | 1024 | 8810 | 512 | 2 | 0.629418 |

Configuration: batch size `128`, max train anchors `1024`, max validation anchors `512`, learning rate `0.001`, seed `20261213`.
