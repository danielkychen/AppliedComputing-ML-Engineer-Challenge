# Quantization sweep: efficientnet_b0_tiny_imagenet

- config: `configs/optimize/efficientnet_b0_tiny_imagenet.yml`
- architecture: `efficientnet` `efficientnet_b0`
- eval images: 1000
- accuracy metric: `top1`
- calibration samples: 512
- CPU: Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz
- AVX2: True; AVX-512: False; VNNI: False
- ORT: 1.32.0
- Two rows removed by hand (`qoperator_u8u8_pc1_minmax`, `qoperator_u8u8_pc1_percentile`): the QOperator quantizer stores per-channel uint8 convolution weights as int8, so they measured u8s8 under a u8u8 label. The grid now leaves them out.

| variant | format | activation_type | weight_type | reduce_range | per_channel | calibrate_method | p50_ms | top1 | delta_vs_fp32 | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp32 |  |  |  |  |  |  | 10.760 | 0.4940 | 0.0000 |  |
| qdq_u8s8_pc0_minmax | qdq | quint8 | qint8 | false | false | minmax | 14.536 | 0.0120 | 0.4820 |  |
| qdq_u8s8_pc0_percentile | qdq | quint8 | qint8 | false | false | percentile | 12.179 | 0.0040 | 0.4900 |  |
| qdq_u8s8_pc1_minmax | qdq | quint8 | qint8 | false | true | minmax | 13.002 | 0.0510 | 0.4430 |  |
| qdq_u8s8_pc1_percentile | qdq | quint8 | qint8 | false | true | percentile | 19.658 | 0.2010 | 0.2930 |  |
| qdq_u8s8rr_pc0_minmax | qdq | quint8 | qint8 | true | false | minmax | 12.226 | 0.0030 | 0.4910 |  |
| qdq_u8s8rr_pc0_percentile | qdq | quint8 | qint8 | true | false | percentile | 12.189 | 0.0090 | 0.4850 |  |
| qdq_u8s8rr_pc1_minmax | qdq | quint8 | qint8 | true | true | minmax | 13.209 | 0.0670 | 0.4270 |  |
| qdq_u8s8rr_pc1_percentile | qdq | quint8 | qint8 | true | true | percentile | 12.295 | 0.2810 | 0.2130 |  |
| qdq_u8u8_pc0_minmax | qdq | quint8 | quint8 | false | false | minmax | 24.811 | 0.0060 | 0.4880 |  |
| qdq_u8u8_pc0_percentile | qdq | quint8 | quint8 | false | false | percentile | 14.660 | 0.0120 | 0.4820 |  |
| qdq_u8u8_pc1_minmax | qdq | quint8 | quint8 | false | true | minmax | 15.387 | 0.0680 | 0.4260 |  |
| qdq_u8u8_pc1_percentile | qdq | quint8 | quint8 | false | true | percentile | 14.716 | 0.2520 | 0.2420 |  |
| qdq_s8s8_pc0_minmax | qdq | qint8 | qint8 | false | false | minmax | 53.933 | 0.0090 | 0.4850 |  |
| qdq_s8s8_pc0_percentile | qdq | qint8 | qint8 | false | false | percentile | 35.794 | 0.0060 | 0.4880 |  |
| qdq_s8s8_pc1_minmax | qdq | qint8 | qint8 | false | true | minmax | 56.939 | 0.0670 | 0.4270 |  |
| qdq_s8s8_pc1_percentile | qdq | qint8 | qint8 | false | true | percentile | 54.718 | 0.2450 | 0.2490 |  |
| qoperator_u8s8_pc0_minmax | qoperator | quint8 | qint8 | false | false | minmax | 12.648 | 0.0120 | 0.4820 |  |
| qoperator_u8s8_pc0_percentile | qoperator | quint8 | qint8 | false | false | percentile | 19.626 | 0.0040 | 0.4900 |  |
| qoperator_u8s8_pc1_minmax | qoperator | quint8 | qint8 | false | true | minmax | 12.240 | 0.0510 | 0.4430 |  |
| qoperator_u8s8_pc1_percentile | qoperator | quint8 | qint8 | false | true | percentile | 12.407 | 0.2010 | 0.2930 |  |
| qoperator_u8s8rr_pc0_minmax | qoperator | quint8 | qint8 | true | false | minmax | 12.939 | 0.0030 | 0.4910 |  |
| qoperator_u8s8rr_pc0_percentile | qoperator | quint8 | qint8 | true | false | percentile | 15.646 | 0.0090 | 0.4850 |  |
| qoperator_u8s8rr_pc1_minmax | qoperator | quint8 | qint8 | true | true | minmax | 12.908 | 0.0670 | 0.4270 |  |
| qoperator_u8s8rr_pc1_percentile | qoperator | quint8 | qint8 | true | true | percentile | 12.355 | 0.2810 | 0.2130 |  |
| qoperator_u8u8_pc0_minmax | qoperator | quint8 | quint8 | false | false | minmax | 15.424 | 0.0060 | 0.4880 |  |
| qoperator_u8u8_pc0_percentile | qoperator | quint8 | quint8 | false | false | percentile | 14.780 | 0.0120 | 0.4820 |  |
| qoperator_s8s8_pc0_minmax | qoperator | qint8 | qint8 | false | false | minmax | 48.470 | 0.0070 | 0.4870 |  |
| qoperator_s8s8_pc0_percentile | qoperator | qint8 | qint8 | false | false | percentile | 46.441 | 0.0050 | 0.4890 |  |
| qoperator_s8s8_pc1_minmax | qoperator | qint8 | qint8 | false | true | minmax | 83.976 | 0.0660 | 0.4280 |  |
| qoperator_s8s8_pc1_percentile | qoperator | qint8 | qint8 | false | true | percentile | 46.624 | 0.2580 | 0.2360 |  |
