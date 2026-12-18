## Normalized scale (Test Split)

| Model | Overall MAE | Overall RMSE | Early MAE | Mid MAE | Late MAE | Late-Early MAE gap |
|---|---:|---:|---:|---:|---:|---:|
| nlinear | 0.011791 | 0.017944 | 0.011550 | 0.012067 | 0.011764 | +0.000214 |
| softmax_attn | 0.014302 | 0.021189 | 0.012267 | 0.015633 | 0.015096 | +0.002829 |
| htu | 0.013919 | 0.020698 | 0.011996 | 0.014577 | 0.015270 | +0.003273 |

## Physical scale (Test Split)

| Model | Overall MAE | Overall RMSE | Early MAE | Mid MAE | Late MAE | Late-Early MAE gap |
|---|---:|---:|---:|---:|---:|---:|
| nlinear | 0.154142 | 0.233011 | 0.149966 | 0.139791 | 0.172884 | +0.022919 |
| softmax_attn | 0.187465 | 0.276131 | 0.156502 | 0.184673 | 0.222636 | +0.066134 |
| htu | 0.181813 | 0.268663 | 0.153448 | 0.170346 | 0.222959 | +0.069512 |
