# Quantization sweep: yolov8n

- config: `configs/optimize/yolov8n.yml`
- architecture: `yolo` `yolov8n`
- eval images: 200
- accuracy metric: `map50_95`
- calibration samples: 512
- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz
- AVX2: True; AVX-512: False; VNNI: False
- ORT: 1.32.0

| variant | format | activation_type | weight_type | reduce_range | per_channel | calibrate_method | p50_ms | map50_95 | delta_vs_fp32 | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 |  |  |  |  |  |  | 90.727 | 0.4189 | 0.0000 |  |
| qdq_u8s8_pc0_minmax | qdq | quint8 | qint8 | false | false | minmax | 97.603 | 0.3338 | 0.0851 |  |
| qdq_u8s8_pc0_percentile | qdq | quint8 | qint8 | false | false | percentile | 106.816 | 0.3514 | 0.0675 |  |
| qdq_u8s8_pc1_minmax | qdq | quint8 | qint8 | false | true | minmax | 101.923 | 0.3584 | 0.0605 |  |
| qdq_u8s8_pc1_percentile | qdq | quint8 | qint8 | false | true | percentile | 96.767 | 0.3759 | 0.0429 |  |
| qdq_u8s8rr_pc0_minmax | qdq | quint8 | qint8 | true | false | minmax | 126.403 | 0.3437 | 0.0752 |  |
| qdq_u8s8rr_pc0_percentile | qdq | quint8 | qint8 | true | false | percentile | 87.074 | 0.3568 | 0.0621 |  |
| qdq_u8s8rr_pc1_minmax | qdq | quint8 | qint8 | true | true | minmax | 93.493 | 0.3939 | 0.0250 |  |
| qdq_u8s8rr_pc1_percentile | qdq | quint8 | qint8 | true | true | percentile | 88.378 | 0.4098 | 0.0091 |  |
| qdq_u8u8_pc0_minmax | qdq | quint8 | quint8 | false | false | minmax | 134.559 | 0.3856 | 0.0333 |  |
| qdq_u8u8_pc0_percentile | qdq | quint8 | quint8 | false | false | percentile | 139.983 | 0.4066 | 0.0123 |  |
| qdq_u8u8_pc1_minmax | qdq | quint8 | quint8 | false | true | minmax | 100.988 | 0.3944 | 0.0245 |  |
| qdq_u8u8_pc1_percentile | qdq | quint8 | quint8 | false | true | percentile | 150.757 | 0.4055 | 0.0133 |  |
| qdq_s8s8_pc0_minmax | qdq | qint8 | qint8 | false | false | minmax | 138.022 | 0.3688 | 0.0501 |  |
| qdq_s8s8_pc0_percentile | qdq | qint8 | qint8 | false | false | percentile | 197.747 | 0.3865 | 0.0324 |  |
| qdq_s8s8_pc1_minmax | qdq | qint8 | qint8 | false | true | minmax | 131.411 | 0.3939 | 0.0250 |  |
| qdq_s8s8_pc1_percentile | qdq | qint8 | qint8 | false | true | percentile | 185.957 | 0.4083 | 0.0106 |  |
| qoperator_u8s8_pc0_minmax | qoperator | quint8 | qint8 | false | false | minmax | 99.286 | 0.3240 | 0.0949 |  |
| qoperator_u8s8_pc0_percentile | qoperator | quint8 | qint8 | false | false | percentile | 115.229 | 0.3462 | 0.0727 |  |
| qoperator_u8s8_pc1_minmax | qoperator | quint8 | qint8 | false | true | minmax | 92.749 | 0.3602 | 0.0587 |  |
| qoperator_u8s8_pc1_percentile | qoperator | quint8 | qint8 | false | true | percentile | 78.036 | 0.3768 | 0.0421 |  |
| qoperator_u8s8rr_pc0_minmax | qoperator | quint8 | qint8 | true | false | minmax | 77.385 | 0.3420 | 0.0768 |  |
| qoperator_u8s8rr_pc0_percentile | qoperator | quint8 | qint8 | true | false | percentile | 148.818 | 0.3581 | 0.0608 |  |
| qoperator_u8s8rr_pc1_minmax | qoperator | quint8 | qint8 | true | true | minmax | 86.640 | 0.3936 | 0.0253 |  |
| qoperator_u8s8rr_pc1_percentile | qoperator | quint8 | qint8 | true | true | percentile | 79.481 | 0.4076 | 0.0113 |  |
| qoperator_u8u8_pc0_minmax | qoperator | quint8 | quint8 | false | false | minmax | 106.193 | 0.3888 | 0.0301 |  |
| qoperator_u8u8_pc0_percentile | qoperator | quint8 | quint8 | false | false | percentile | 97.794 | 0.3996 | 0.0192 |  |
| qoperator_s8s8_pc0_minmax | qoperator | qint8 | qint8 | false | false | minmax | 384.453 | 0.3727 | 0.0462 |  |
| qoperator_s8s8_pc0_percentile | qoperator | qint8 | qint8 | false | false | percentile | 398.839 | 0.3834 | 0.0355 |  |
| qoperator_s8s8_pc1_minmax | qoperator | qint8 | qint8 | false | true | minmax | 412.510 | 0.3958 | 0.0231 |  |
| qoperator_s8s8_pc1_percentile | qoperator | qint8 | qint8 | false | true | percentile | 410.333 | 0.4056 | 0.0133 |  |
