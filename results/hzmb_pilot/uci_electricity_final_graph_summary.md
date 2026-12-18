## Normalized scale (Test Split)

| Model | Overall MAE | Overall RMSE | Early MAE | Mid MAE | Late MAE | Late-Early MAE gap |
|---|---:|---:|---:|---:|---:|---:|
| nlinear | 0.246282 | 0.522333 | 0.168528 | 0.254783 | 0.315536 | +0.147008 |
| softmax_attn | 0.246362 | 0.521392 | 0.168458 | 0.254864 | 0.315763 | +0.147305 |
| htu | 0.246679 | 0.521482 | 0.168702 | 0.255215 | 0.316121 | +0.147419 |

## Physical scale (Test Split)

| Model | Overall MAE | Overall RMSE | Early MAE | Mid MAE | Late MAE | Late-Early MAE gap |
|---|---:|---:|---:|---:|---:|---:|
| nlinear | 68.079606 | 352.998944 | 75.181893 | 48.860049 | 80.196877 | +5.014983 |
| softmax_attn | 67.653434 | 349.557939 | 75.063616 | 48.842665 | 79.054022 | +3.990406 |
| htu | 68.103896 | 352.617167 | 75.208860 | 48.960898 | 80.141931 | +4.933071 |
