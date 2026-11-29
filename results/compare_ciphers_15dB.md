AWGN 15.0 dB, 3 latents (28x512) per row

| attack          | cipher        | accepted |  exact | important |  NMSE dB |     ksym |  s/img |
|-----------------|---------------|----------|--------|-----------|----------|----------|--------|
| none            | cifrar        |     100% |   100% |      100% |     -inf |     1305 |   4.18 |
| none            | cifrar_r      |     100% |   100% |      100% |     -inf |     6455 |   0.21 |
| none            | cifrar_r_arq  |     100% |   100% |      100% |     -inf |     6581 |   0.23 |
| jamming         | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   4.27 |
| jamming         | cifrar_r      |       0% |     0% |        0% |      0.0 |     6455 |   2.18 |
| jamming         | cifrar_r_arq  |       0% |     0% |        0% |      0.0 |       26 |   0.01 |
| bit_flooding    | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   4.17 |
| bit_flooding    | cifrar_r      |     100% |     0% |        0% |    -16.4 |     6455 |   0.26 |
| bit_flooding    | cifrar_r_arq  |     100% |     0% |      100% |    -40.7 |    23293 |   0.96 |
| replay          | cifrar        |      33% |    33% |       33% |     -1.8 |     1305 |   4.13 |
| replay          | cifrar_r      |      33% |    33% |       33% |     -1.8 |     6455 |   0.75 |
| replay          | cifrar_r_arq  |      33% |     0% |       33% |     -1.7 |     7813 |   0.88 |
| pilot_spoofing  | cifrar        |     100% |   100% |      100% |     -inf |     1305 |   4.11 |
| pilot_spoofing  | cifrar_r      |     100% |   100% |      100% |     -inf |     6455 |   0.19 |
| pilot_spoofing  | cifrar_r_arq  |     100% |   100% |      100% |     -inf |     6576 |   0.20 |
| fading          | cifrar        |     100% |   100% |      100% |     -inf |     1305 |   4.25 |
| fading          | cifrar_r      |     100% |   100% |      100% |     -inf |     6455 |   0.36 |
| fading          | cifrar_r_arq  |     100% |   100% |      100% |     -inf |     6579 |   0.36 |
| eavesdrop_null  | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   4.41 |
| eavesdrop_null  | cifrar_r      |     100% |     0% |        0% |    -16.0 |     6455 |   0.25 |
| eavesdrop_null  | cifrar_r_arq  |     100% |     0% |      100% |    -39.7 |    23288 |   0.90 |
| interleave      | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   4.31 |
| interleave      | cifrar_r      |       0% |     0% |        0% |      0.0 |     6455 |   2.03 |
| interleave      | cifrar_r_arq  |       0% |     0% |        0% |      0.0 |       26 |   0.01 |
| bit_insertion   | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   2.61 |
| bit_insertion   | cifrar_r      |     100% |     0% |        0% |    -17.9 |     6455 |   0.61 |
| bit_insertion   | cifrar_r_arq  |     100% |     0% |      100% |    -35.7 |    15474 |   1.41 |
| bit_deletion    | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   2.66 |
| bit_deletion    | cifrar_r      |     100% |   100% |      100% |     -inf |     6455 |   0.22 |
| bit_deletion    | cifrar_r_arq  |     100% |   100% |      100% |     -inf |     6582 |   0.21 |
| targeted_flip   | cifrar        |       0% |     0% |        0% |      0.0 |     1305 |   4.12 |
| targeted_flip   | cifrar_r      |     100% |     0% |        0% |    -20.1 |     6455 |   0.19 |
| targeted_flip   | cifrar_r_arq  |     100% |     0% |      100% |    -44.9 |    21081 |   0.62 |
