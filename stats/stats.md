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

## Face detection rate

| person_id   |   frames |   failures |   detection_rate_% |
|:------------|---------:|-----------:|-------------------:|
| d3s_sub1    |      381 |          0 |                100 |
| d3s_sub2    |      610 |          0 |                100 |
| d3s_sub3    |      328 |          0 |                100 |
