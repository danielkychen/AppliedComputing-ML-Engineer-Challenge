# Drift calibration: efficientnet_b0_tiny_imagenet

- Config: `configs/drift/efficientnet_b0_tiny_imagenet.yml`
- Windows: 20
- Window size: 10000
- Thresholds: max_psi=0.25, alpha=0.01, max_ks_frac_failed=0.1
- False-alarm rate: 0.00% (0/20)

## Detection rate by corruption

| corruption | severity | detection rate | detected / windows |
| --- | --- | --- | --- |
| brightness | 1 | 95.00% | 19/20 |
| brightness | 2 | 100.00% | 20/20 |
| brightness | 3 | 100.00% | 20/20 |
| brightness | 4 | 100.00% | 20/20 |
| brightness | 5 | 100.00% | 20/20 |
| gaussian_blur | 1 | 100.00% | 20/20 |
| gaussian_blur | 2 | 100.00% | 20/20 |
| gaussian_blur | 3 | 100.00% | 20/20 |
| gaussian_blur | 4 | 100.00% | 20/20 |
| gaussian_blur | 5 | 100.00% | 20/20 |
| gaussian_noise | 1 | 100.00% | 20/20 |
| gaussian_noise | 2 | 100.00% | 20/20 |
| gaussian_noise | 3 | 100.00% | 20/20 |
| gaussian_noise | 4 | 100.00% | 20/20 |
| gaussian_noise | 5 | 100.00% | 20/20 |
| jpeg | 1 | 100.00% | 20/20 |
| jpeg | 2 | 100.00% | 20/20 |
| jpeg | 3 | 100.00% | 20/20 |
| jpeg | 4 | 100.00% | 20/20 |
| jpeg | 5 | 100.00% | 20/20 |

## First detected severity

A corruption is detected at the lowest severity whose detection rate is at least 50%.

| corruption | severity |
| --- | --- |
| brightness | 1 |
| gaussian_blur | 1 |
| gaussian_noise | 1 |
| jpeg | 1 |
