# Quantization sweep: resnet50_cifar100

- config: `configs/optimize/resnet50_cifar100.yml`
- architecture: `resnet` `resnet50`
- eval images: 1000
- accuracy metric: `top1`
- calibration samples: 512
- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz
- AVX2: True; AVX-512: False; VNNI: False
- ORT: 1.32.0

| variant | format | activation_type | weight_type | reduce_range | per_channel | calibrate_method | p50_ms | top1 | delta_vs_fp32 | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 |  |  |  |  |  |  | 51.397 | 0.6160 | 0.0000 |  |
| qdq_u8s8_pc0_minmax | qdq | quint8 | qint8 | false | false | minmax | 32.115 | 0.1620 | 0.4540 |  |
| qdq_u8s8_pc0_percentile | qdq | quint8 | qint8 | false | false | percentile | 53.267 | 0.2430 | 0.3730 |  |
| qdq_u8s8_pc1_minmax | qdq | quint8 | qint8 | false | true | minmax | 55.030 | 0.2110 | 0.4050 |  |
| qdq_u8s8_pc1_percentile | qdq | quint8 | qint8 | false | true | percentile | 53.506 | 0.3490 | 0.2670 |  |
| qdq_u8s8rr_pc0_minmax | qdq | quint8 | qint8 | true | false | minmax | 32.199 | 0.0370 | 0.5790 |  |
| qdq_u8s8rr_pc0_percentile | qdq | quint8 | qint8 | true | false | percentile | 30.821 | 0.0580 | 0.5580 |  |
| qdq_u8s8rr_pc1_minmax | qdq | quint8 | qint8 | true | true | minmax | 32.143 | 0.3390 | 0.2770 |  |
| qdq_u8s8rr_pc1_percentile | qdq | quint8 | qint8 | true | true | percentile | 53.353 | 0.5250 | 0.0910 |  |
| qdq_u8u8_pc0_minmax | qdq | quint8 | quint8 | false | false | minmax | 46.353 | 0.2180 | 0.3980 |  |
| qdq_u8u8_pc0_percentile | qdq | quint8 | quint8 | false | false | percentile | 44.537 | 0.3350 | 0.2810 |  |
| qdq_u8u8_pc1_minmax | qdq | quint8 | quint8 | false | true | minmax | 46.416 | 0.3890 | 0.2270 |  |
| qdq_u8u8_pc1_percentile | qdq | quint8 | quint8 | false | true | percentile | 45.046 | 0.5490 | 0.0670 |  |
| qdq_s8s8_pc0_minmax | qdq | qint8 | qint8 | false | false | minmax | 91.441 | 0.1590 | 0.4570 |  |
| qdq_s8s8_pc0_percentile | qdq | qint8 | qint8 | false | false | percentile | 55.967 | 0.2450 | 0.3710 |  |
| qdq_s8s8_pc1_minmax | qdq | qint8 | qint8 | false | true | minmax | 57.225 | 0.2160 | 0.4000 |  |
| qdq_s8s8_pc1_percentile | qdq | qint8 | qint8 | false | true | percentile | 56.316 | 0.3460 | 0.2700 |  |
| qoperator_u8s8_pc0_minmax | qoperator | quint8 | qint8 | false | false | minmax | 32.048 | 0.1620 | 0.4540 |  |
| qoperator_u8s8_pc0_percentile | qoperator | quint8 | qint8 | false | false | percentile | 30.931 | 0.2430 | 0.3730 |  |
| qoperator_u8s8_pc1_minmax | qoperator | quint8 | qint8 | false | true | minmax | 32.438 | 0.2110 | 0.4050 |  |
| qoperator_u8s8_pc1_percentile | qoperator | quint8 | qint8 | false | true | percentile | 31.065 | 0.3490 | 0.2670 |  |
| qoperator_u8s8rr_pc0_minmax | qoperator | quint8 | qint8 | true | false | minmax | 55.173 | 0.0370 | 0.5790 |  |
| qoperator_u8s8rr_pc0_percentile | qoperator | quint8 | qint8 | true | false | percentile | 30.842 | 0.0580 | 0.5580 |  |
| qoperator_u8s8rr_pc1_minmax | qoperator | quint8 | qint8 | true | true | minmax | 32.260 | 0.3390 | 0.2770 |  |
| qoperator_u8s8rr_pc1_percentile | qoperator | quint8 | qint8 | true | true | percentile | 31.088 | 0.5250 | 0.0910 |  |
| qoperator_u8u8_pc0_minmax | qoperator | quint8 | quint8 | false | false | minmax | 46.379 | 0.2180 | 0.3980 |  |
| qoperator_u8u8_pc0_percentile | qoperator | quint8 | quint8 | false | false | percentile | 44.543 | 0.3350 | 0.2810 |  |
| qoperator_s8s8_pc0_minmax | qoperator | qint8 | qint8 | false | false | minmax | 308.206 | 0.1540 | 0.4620 |  |
| qoperator_s8s8_pc0_percentile | qoperator | qint8 | qint8 | false | false | percentile | 302.740 | 0.2410 | 0.3750 |  |
| qoperator_s8s8_pc1_minmax | qoperator | qint8 | qint8 | false | true | minmax | 550.994 | 0.3630 | 0.2530 |  |
| qoperator_s8s8_pc1_percentile | qoperator | qint8 | qint8 | false | true | percentile | 302.218 | 0.5610 | 0.0550 |  |
