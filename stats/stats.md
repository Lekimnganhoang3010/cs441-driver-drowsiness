# Dataset stats

Split check: 16 people, no person in both train and val

## Frames (manifest, before cropping)

Unit: frames; each eye frame later gives 2 crops (L, R)

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |    3417 |  1088 |    4505 |
| ('eye', 'open')      |   10196 |  3486 |   13682 |
| ('mouth', 'no_yawn') |   10196 |  3486 |   13682 |
| ('mouth', 'yawn')    |    1058 |   578 |    1636 |
| ('total', '')        |   24867 |  8638 |   33505 |

### Per person

|                        |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:-----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1')  |                 157 |               166 |                    166 |                  58 |             547 |
| ('train', 'd3s_sub2')  |                 316 |               243 |                    243 |                  51 |             853 |
| ('train', 'dmd_gA_1')  |                 272 |               780 |                    780 |                 114 |            1946 |
| ('train', 'dmd_gA_5')  |                 272 |               755 |                    755 |                  77 |            1859 |
| ('train', 'dmd_gB_10') |                 568 |              1634 |                   1634 |                 188 |            4024 |
| ('train', 'dmd_gB_6')  |                 103 |               931 |                    931 |                 118 |            2083 |
| ('train', 'dmd_gB_7')  |                 356 |               659 |                    659 |                 163 |            1837 |
| ('train', 'dmd_gC_13') |                 127 |               934 |                    934 |                  41 |            2036 |
| ('train', 'dmd_gC_14') |                 192 |               913 |                    913 |                   8 |            2026 |
| ('train', 'dmd_gZ_33') |                 498 |              1670 |                   1670 |                  95 |            3933 |
| ('train', 'dmd_gZ_36') |                 262 |               791 |                    791 |                  76 |            1920 |
| ('train', 'dmd_gZ_37') |                 294 |               720 |                    720 |                  69 |            1803 |
| ('val', 'd3s_sub3')    |                 145 |               123 |                    123 |                  60 |             451 |
| ('val', 'dmd_gB_9')    |                 253 |               775 |                    775 |                  78 |            1881 |
| ('val', 'dmd_gE_29')   |                 325 |               693 |                    693 |                 136 |            1847 |
| ('val', 'dmd_gF_23')   |                 365 |              1895 |                   1895 |                 304 |            4459 |
| ('total', '')          |                4505 |             13682 |                  13682 |                1636 |           33505 |

### Per condition

|                      |   ir=0, glasses=0, day |   ir=0, glasses=1, day |
|:---------------------|-----------------------:|-----------------------:|
| ('eye', 'closed')    |                   3646 |                    859 |
| ('eye', 'open')      |                  11418 |                   2264 |
| ('mouth', 'no_yawn') |                  11418 |                   2264 |
| ('mouth', 'yawn')    |                   1310 |                    326 |

### Flags

- **eye/train** imbalanced: open=10196, closed=3417 (ratio 0.34)
- **eye/val** imbalanced: open=3486, closed=1088 (ratio 0.31)
- **mouth/train** imbalanced: no_yawn=10196, yawn=1058 (ratio 0.10)
- **mouth/val** imbalanced: no_yawn=3486, yawn=578 (ratio 0.17)
- Single modality (all RGB or all IR)

## Crops (data/, after cropping)

Unit: saved crop images

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |    6834 |  2176 |    9010 |
| ('eye', 'open')      |   20378 |  6968 |   27346 |
| ('mouth', 'no_yawn') |   10189 |  3484 |   13673 |
| ('mouth', 'yawn')    |    1058 |   578 |    1636 |
| ('total', '')        |   38459 | 13206 |   51665 |

### Per person

|                        |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:-----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1')  |                 314 |               332 |                    166 |                  58 |             870 |
| ('train', 'd3s_sub2')  |                 632 |               486 |                    243 |                  51 |            1412 |
| ('train', 'dmd_gA_1')  |                 544 |              1554 |                    777 |                 114 |            2989 |
| ('train', 'dmd_gA_5')  |                 544 |              1510 |                    755 |                  77 |            2886 |
| ('train', 'dmd_gB_10') |                1136 |              3268 |                   1634 |                 188 |            6226 |
| ('train', 'dmd_gB_6')  |                 206 |              1858 |                    929 |                 118 |            3111 |
| ('train', 'dmd_gB_7')  |                 712 |              1314 |                    657 |                 163 |            2846 |
| ('train', 'dmd_gC_13') |                 254 |              1868 |                    934 |                  41 |            3097 |
| ('train', 'dmd_gC_14') |                 384 |              1826 |                    913 |                   8 |            3131 |
| ('train', 'dmd_gZ_33') |                 996 |              3340 |                   1670 |                  95 |            6101 |
| ('train', 'dmd_gZ_36') |                 524 |              1582 |                    791 |                  76 |            2973 |
| ('train', 'dmd_gZ_37') |                 588 |              1440 |                    720 |                  69 |            2817 |
| ('val', 'd3s_sub3')    |                 290 |               246 |                    123 |                  60 |             719 |
| ('val', 'dmd_gB_9')    |                 506 |              1550 |                    775 |                  78 |            2909 |
| ('val', 'dmd_gE_29')   |                 650 |              1384 |                    692 |                 136 |            2862 |
| ('val', 'dmd_gF_23')   |                 730 |              3788 |                   1894 |                 304 |            6716 |
| ('total', '')          |                9010 |             27346 |                  13673 |                1636 |           51665 |

### Per condition

|                      |   ir=0, glasses=0, day |   ir=0, glasses=1, day |
|:---------------------|-----------------------:|-----------------------:|
| ('eye', 'closed')    |                   7292 |                   1718 |
| ('eye', 'open')      |                  22826 |                   4520 |
| ('mouth', 'no_yawn') |                  11413 |                   2260 |
| ('mouth', 'yawn')    |                   1310 |                    326 |

### Flags

- **eye/train** imbalanced: open=20378, closed=6834 (ratio 0.34)
- **eye/val** imbalanced: open=6968, closed=2176 (ratio 0.31)
- **mouth/train** imbalanced: no_yawn=10189, yawn=1058 (ratio 0.10)
- **mouth/val** imbalanced: no_yawn=3484, yawn=578 (ratio 0.17)
- Single modality (all RGB or all IR)

## EAR / MAR by class (per frame)

EAR for eye frames, MAR for mouth frames. A good threshold sits between the classes' ranges.

|                               | metric   |   frames |   mean |   p10 |   median |   p90 |
|:------------------------------|:---------|---------:|-------:|------:|---------:|------:|
| ('eye', 'train', 'closed')    | EAR      |     3417 |  0.079 | 0.022 |    0.057 | 0.177 |
| ('eye', 'train', 'open')      | EAR      |    10189 |  0.279 | 0.224 |    0.279 | 0.333 |
| ('eye', 'val', 'closed')      | EAR      |     1088 |  0.089 | 0.021 |    0.083 | 0.166 |
| ('eye', 'val', 'open')        | EAR      |     3484 |  0.28  | 0.232 |    0.283 | 0.315 |
| ('mouth', 'train', 'no_yawn') | MAR      |    10189 |  0.022 | 0.002 |    0.006 | 0.024 |
| ('mouth', 'train', 'yawn')    | MAR      |     1058 |  0.758 | 0.556 |    0.725 | 1.05  |
| ('mouth', 'val', 'no_yawn')   | MAR      |     3484 |  0.039 | 0.003 |    0.007 | 0.146 |
| ('mouth', 'val', 'yawn')      | MAR      |      578 |  0.72  | 0.522 |    0.708 | 0.982 |

## Face detection rate

| person_id   |   frames |   failures |   detection_rate_% |
|:------------|---------:|-----------:|-------------------:|
| d3s_sub1    |      381 |          0 |              100   |
| d3s_sub2    |      610 |          0 |              100   |
| d3s_sub3    |      328 |          0 |              100   |
| dmd_gA_1    |     1166 |          3 |               99.7 |
| dmd_gA_5    |     1104 |          0 |              100   |
| dmd_gB_10   |     2390 |          0 |              100   |
| dmd_gB_6    |     1152 |          2 |               99.8 |
| dmd_gB_7    |     1178 |          2 |               99.8 |
| dmd_gB_9    |     1106 |          0 |              100   |
| dmd_gC_13   |     1102 |          0 |              100   |
| dmd_gC_14   |     1113 |          0 |              100   |
| dmd_gE_29   |     1154 |          1 |               99.9 |
| dmd_gF_23   |     2564 |          1 |              100   |
| dmd_gZ_33   |     2263 |          0 |              100   |
| dmd_gZ_36   |     1129 |          0 |              100   |
| dmd_gZ_37   |     1083 |          0 |              100   |
