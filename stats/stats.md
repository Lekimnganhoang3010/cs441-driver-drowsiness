# Dataset stats

Split check: 16 people, no person in both train and val

## Frames (manifest, before cropping)

Unit: frames; each eye frame later gives 2 crops (L, R)

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |    3217 |  1064 |    4281 |
| ('eye', 'open')      |   10180 |  3481 |   13661 |
| ('mouth', 'no_yawn') |    9655 |  3024 |   12679 |
| ('mouth', 'yawn')    |    1982 |  1073 |    3055 |
| ('total', '')        |   25034 |  8642 |   33676 |

### Per person

|                        |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:-----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1')  |                 157 |               166 |                    166 |                  58 |             547 |
| ('train', 'd3s_sub2')  |                 316 |               243 |                    243 |                  51 |             853 |
| ('train', 'dmd_gA_1')  |                 269 |               777 |                    717 |                 227 |            1990 |
| ('train', 'dmd_gA_5')  |                 265 |               755 |                    731 |                 154 |            1905 |
| ('train', 'dmd_gB_10') |                 563 |              1633 |                   1482 |                 376 |            4054 |
| ('train', 'dmd_gB_6')  |                 103 |               925 |                    885 |                 226 |            2139 |
| ('train', 'dmd_gB_7')  |                 303 |               653 |                    639 |                 324 |            1919 |
| ('train', 'dmd_gC_13') |                 122 |               934 |                    859 |                  76 |            1991 |
| ('train', 'dmd_gC_14') |                 176 |               913 |                    866 |                  15 |            1970 |
| ('train', 'dmd_gZ_33') |                 473 |              1670 |                   1569 |                 189 |            3901 |
| ('train', 'dmd_gZ_36') |                 235 |               791 |                    785 |                 150 |            1961 |
| ('train', 'dmd_gZ_37') |                 235 |               720 |                    713 |                 136 |            1804 |
| ('val', 'd3s_sub3')    |                 145 |               123 |                    123 |                  60 |             451 |
| ('val', 'dmd_gB_9')    |                 245 |               774 |                    732 |                 154 |            1905 |
| ('val', 'dmd_gE_29')   |                 314 |               692 |                    605 |                 269 |            1880 |
| ('val', 'dmd_gF_23')   |                 360 |              1892 |                   1564 |                 590 |            4406 |
| ('total', '')          |                4281 |             13661 |                  12679 |                3055 |           33676 |

### Per condition

|                      |   ir=0, glasses=0, day |   ir=0, glasses=1, day |
|:---------------------|-----------------------:|-----------------------:|
| ('eye', 'closed')    |                   3463 |                    818 |
| ('eye', 'open')      |                  11401 |                   2260 |
| ('mouth', 'no_yawn') |                  10572 |                   2107 |
| ('mouth', 'yawn')    |                   2409 |                    646 |

### Flags

- **eye/train** imbalanced: open=10180, closed=3217 (ratio 0.32)
- **eye/val** imbalanced: open=3481, closed=1064 (ratio 0.31)
- **mouth/train** imbalanced: no_yawn=9655, yawn=1982 (ratio 0.21)
- **mouth/val** imbalanced: no_yawn=3024, yawn=1073 (ratio 0.35)
- Single modality (all RGB or all IR)

## Crops (data/, after cropping)

Unit: saved crop images

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |    6434 |  2128 |    8562 |
| ('eye', 'open')      |   20360 |  6962 |   27322 |
| ('mouth', 'no_yawn') |    9655 |  3024 |   12679 |
| ('mouth', 'yawn')    |    1982 |  1073 |    3055 |
| ('total', '')        |   38431 | 13187 |   51618 |

### Per person

|                        |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:-----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1')  |                 314 |               332 |                    166 |                  58 |             870 |
| ('train', 'd3s_sub2')  |                 632 |               486 |                    243 |                  51 |            1412 |
| ('train', 'dmd_gA_1')  |                 538 |              1554 |                    717 |                 227 |            3036 |
| ('train', 'dmd_gA_5')  |                 530 |              1510 |                    731 |                 154 |            2925 |
| ('train', 'dmd_gB_10') |                1126 |              3266 |                   1482 |                 376 |            6250 |
| ('train', 'dmd_gB_6')  |                 206 |              1850 |                    885 |                 226 |            3167 |
| ('train', 'dmd_gB_7')  |                 606 |              1306 |                    639 |                 324 |            2875 |
| ('train', 'dmd_gC_13') |                 244 |              1868 |                    859 |                  76 |            3047 |
| ('train', 'dmd_gC_14') |                 352 |              1826 |                    866 |                  15 |            3059 |
| ('train', 'dmd_gZ_33') |                 946 |              3340 |                   1569 |                 189 |            6044 |
| ('train', 'dmd_gZ_36') |                 470 |              1582 |                    785 |                 150 |            2987 |
| ('train', 'dmd_gZ_37') |                 470 |              1440 |                    713 |                 136 |            2759 |
| ('val', 'd3s_sub3')    |                 290 |               246 |                    123 |                  60 |             719 |
| ('val', 'dmd_gB_9')    |                 490 |              1548 |                    732 |                 154 |            2924 |
| ('val', 'dmd_gE_29')   |                 628 |              1384 |                    605 |                 269 |            2886 |
| ('val', 'dmd_gF_23')   |                 720 |              3784 |                   1564 |                 590 |            6658 |
| ('total', '')          |                8562 |             27322 |                  12679 |                3055 |           51618 |

### Per condition

|                      |   ir=0, glasses=0, day |   ir=0, glasses=1, day |
|:---------------------|-----------------------:|-----------------------:|
| ('eye', 'closed')    |                   6926 |                   1636 |
| ('eye', 'open')      |                  22802 |                   4520 |
| ('mouth', 'no_yawn') |                  10572 |                   2107 |
| ('mouth', 'yawn')    |                   2409 |                    646 |

### Flags

- **eye/train** imbalanced: open=20360, closed=6434 (ratio 0.32)
- **eye/val** imbalanced: open=6962, closed=2128 (ratio 0.31)
- **mouth/train** imbalanced: no_yawn=9655, yawn=1982 (ratio 0.21)
- **mouth/val** imbalanced: no_yawn=3024, yawn=1073 (ratio 0.35)
- Single modality (all RGB or all IR)

## EAR / MAR by class (per frame)

EAR for eye frames, MAR for mouth frames. A good threshold sits between the classes' ranges.

|                               | metric   |   frames |   mean |   p10 |   median |   p90 |
|:------------------------------|:---------|---------:|-------:|------:|---------:|------:|
| ('eye', 'train', 'closed')    | EAR      |     3217 |  0.072 | 0.022 |    0.052 | 0.16  |
| ('eye', 'train', 'open')      | EAR      |    10180 |  0.279 | 0.224 |    0.279 | 0.333 |
| ('eye', 'val', 'closed')      | EAR      |     1064 |  0.087 | 0.021 |    0.081 | 0.16  |
| ('eye', 'val', 'open')        | EAR      |     3481 |  0.28  | 0.232 |    0.283 | 0.315 |
| ('mouth', 'train', 'no_yawn') | MAR      |     9655 |  0.016 | 0.002 |    0.005 | 0.017 |
| ('mouth', 'train', 'yawn')    | MAR      |     1982 |  0.76  | 0.562 |    0.723 | 1.056 |
| ('mouth', 'val', 'no_yawn')   | MAR      |     3024 |  0.029 | 0.002 |    0.006 | 0.124 |
| ('mouth', 'val', 'yawn')      | MAR      |     1073 |  0.729 | 0.538 |    0.711 | 0.991 |

## Face detection rate

| person_id   |   frames |   failures |   detection_rate_% |
|:------------|---------:|-----------:|-------------------:|
| d3s_sub1    |      381 |          0 |                100 |
| d3s_sub2    |      610 |          0 |                100 |
| d3s_sub3    |      328 |          0 |                100 |
| dmd_gA_1    |     1273 |          0 |                100 |
| dmd_gA_5    |     1174 |          0 |                100 |
| dmd_gB_10   |     2572 |          0 |                100 |
| dmd_gB_6    |     1258 |          0 |                100 |
| dmd_gB_7    |     1282 |          0 |                100 |
| dmd_gB_9    |     1174 |          0 |                100 |
| dmd_gC_13   |     1132 |          0 |                100 |
| dmd_gC_14   |     1104 |          0 |                100 |
| dmd_gE_29   |     1275 |          0 |                100 |
| dmd_gF_23   |     2844 |          0 |                100 |
| dmd_gZ_33   |     2332 |          0 |                100 |
| dmd_gZ_36   |     1176 |          0 |                100 |
| dmd_gZ_37   |     1091 |          0 |                100 |
