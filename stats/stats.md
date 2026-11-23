# Dataset stats

Split check: 3 people, no person in both train and val

## Frames (manifest, before cropping)

Unit: frames; each eye frame later gives 2 crops (L, R)

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |     473 |   145 |     618 |
| ('eye', 'open')      |     409 |   123 |     532 |
| ('mouth', 'no_yawn') |     409 |   123 |     532 |
| ('mouth', 'yawn')    |     109 |    60 |     169 |
| ('total', '')        |    1400 |   451 |    1851 |

### Per person

|                       |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1') |                 157 |               166 |                    166 |                  58 |             547 |
| ('train', 'd3s_sub2') |                 316 |               243 |                    243 |                  51 |             853 |
| ('val', 'd3s_sub3')   |                 145 |               123 |                    123 |                  60 |             451 |
| ('total', '')         |                 618 |               532 |                    532 |                 169 |            1851 |

### Per condition

|                      |   ir=0, glasses=0, day |
|:---------------------|-----------------------:|
| ('eye', 'closed')    |                    618 |
| ('eye', 'open')      |                    532 |
| ('mouth', 'no_yawn') |                    532 |
| ('mouth', 'yawn')    |                    169 |

### Flags

- **mouth/train** imbalanced: no_yawn=409, yawn=109 (ratio 0.27)
- **mouth/val** imbalanced: no_yawn=123, yawn=60 (ratio 0.49)
- **mouth/val/yawn** only 60 images (< 100)
- No glasses variation -> glasses robustness can't be measured on this data
- Single modality (all RGB or all IR)

## Crops (data/, after cropping)

Unit: saved crop images

### Per class and subset

|                      |   train |   val |   total |
|:---------------------|--------:|------:|--------:|
| ('eye', 'closed')    |     946 |   290 |    1236 |
| ('eye', 'open')      |     818 |   246 |    1064 |
| ('mouth', 'no_yawn') |     409 |   123 |     532 |
| ('mouth', 'yawn')    |     109 |    60 |     169 |
| ('total', '')        |    2282 |   719 |    3001 |

### Per person

|                       |   ('eye', 'closed') |   ('eye', 'open') |   ('mouth', 'no_yawn') |   ('mouth', 'yawn') |   ('total', '') |
|:----------------------|--------------------:|------------------:|-----------------------:|--------------------:|----------------:|
| ('train', 'd3s_sub1') |                 314 |               332 |                    166 |                  58 |             870 |
| ('train', 'd3s_sub2') |                 632 |               486 |                    243 |                  51 |            1412 |
| ('val', 'd3s_sub3')   |                 290 |               246 |                    123 |                  60 |             719 |
| ('total', '')         |                1236 |              1064 |                    532 |                 169 |            3001 |

### Per condition

|                      |   ir=0, glasses=0, day |
|:---------------------|-----------------------:|
| ('eye', 'closed')    |                   1236 |
| ('eye', 'open')      |                   1064 |
| ('mouth', 'no_yawn') |                    532 |
| ('mouth', 'yawn')    |                    169 |

### Flags

- **mouth/train** imbalanced: no_yawn=409, yawn=109 (ratio 0.27)
- **mouth/val** imbalanced: no_yawn=123, yawn=60 (ratio 0.49)
- **mouth/val/yawn** only 60 images (< 100)
- No glasses variation -> glasses robustness can't be measured on this data
- Single modality (all RGB or all IR)

## EAR / MAR by class (per frame)

EAR for eye frames, MAR for mouth frames. A good threshold sits between the classes' ranges.

|                               | metric   |   frames |   mean |   p10 |   median |   p90 |
|:------------------------------|:---------|---------:|-------:|------:|---------:|------:|
| ('eye', 'train', 'closed')    | EAR      |      473 |  0.033 | 0.016 |    0.028 | 0.051 |
| ('eye', 'train', 'open')      | EAR      |      409 |  0.204 | 0.12  |    0.223 | 0.253 |
| ('eye', 'val', 'closed')      | EAR      |      145 |  0.052 | 0.021 |    0.034 | 0.133 |
| ('eye', 'val', 'open')        | EAR      |      123 |  0.246 | 0.19  |    0.254 | 0.292 |
| ('mouth', 'train', 'no_yawn') | MAR      |      409 |  0.033 | 0.003 |    0.007 | 0.153 |
| ('mouth', 'train', 'yawn')    | MAR      |      109 |  0.789 | 0.516 |    0.805 | 1.009 |
| ('mouth', 'val', 'no_yawn')   | MAR      |      123 |  0.047 | 0.003 |    0.009 | 0.194 |
| ('mouth', 'val', 'yawn')      | MAR      |       60 |  0.677 | 0.494 |    0.73  | 0.803 |

## Face detection rate

| person_id   |   frames |   failures |   detection_rate_% |
|:------------|---------:|-----------:|-------------------:|
| d3s_sub1    |      381 |          0 |                100 |
| d3s_sub2    |      610 |          0 |                100 |
| d3s_sub3    |      328 |          0 |                100 |
