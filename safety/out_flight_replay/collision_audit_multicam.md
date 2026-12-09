# Six-camera collision audit

Grid 0.04 s, d_min 0.1102 m, v_rel bound 1.4 m/s. Excluded pair-seconds by evidence: {'ball-ball': 449.3, 'ball-tube': 432.8, 'cleared_gap': 42.0, 'tube-tube': 92.7}.

Like for like, on the 1951.2 pair-seconds both audits scored (same pairs): six-camera excluded / candidate / blind 40.6 / 26.4 / 34.0 % vs legacy 23.2 / 46.8 / 31.5 %. The six-camera universe has four robots in every parabola (the legacy audit scored only robots the rod pair saw), so the flight totals are over more pair-seconds.

| parabola | window s | robots | excluded % | candidate % | blind % | legacy excl/cand/blind % | closest stereo pair | at t_ref s | close approaches < 20 cm |
|---|---|---|---|---|---|---|---|---|---|
| p00 | 21.0 | 4 | 17.4 | 47.5 | 36.0 | 2.4 / 66.4 / 32.5 (4 robots) | 10.9 cm Barbie (Z6) / Dora (Z5) | 80.88 | 2 |
| p01 | 32.0 | 4 | 37.9 | 28.4 | 34.5 | 14.4 / 61.0 / 25.6 (3 robots) | 24.5 cm Pembroke (Z3) / Wakanda (Z4) | 945.84 | 0 |
| p02 | 25.4 | 4 | 39.1 | 31.0 | 31.2 | 24.6 / 50.2 / 27.0 (4 robots) | 12.4 cm Pembroke (Z3) / Wakanda (Z4) | 1128.68 | 5 |
| p03 | 27.1 | 4 | 35.6 | 15.9 | 49.9 | 23.4 / 54.5 / 24.5 (3 robots) | 5.3 cm Dora (Z5) / Wakanda (Z4) | 1298.84 | 1 |
| p04 | 26.7 | 4 | 49.1 | 15.5 | 36.8 | 47.9 / 23.7 / 29.7 (3 robots) | 2.7 cm Barbie (Z6) / Dora (Z5) | 1486.32 | 2 |
| p05 | 22.6 | 4 | 46.1 | 27.6 | 27.4 | 35.8 / 31.4 / 34.4 (4 robots) | 15.8 cm Barbie (Z6) / Dora (Z5) | 1663.24 | 2 |
| p06 | 25.4 | 4 | 53.9 | 36.0 | 10.4 | 15.7 / 79.9 / 5.5 (3 robots) | 18.1 cm Dora (Z5) / Pembroke (Z3) | 21.04 | 4 |
| p07 | 15.4 | 4 | 42.1 | 15.3 | 43.5 | 47.2 / 12.6 / 40.9 (3 robots) | 3.4 cm Pembroke (Z3) / Wakanda (Z4) | 262.56 | 4 |
| p08 | 28.4 | 4 | 54.2 | 31.6 | 14.8 | 23.3 / 64.7 / 13.2 (4 robots) | 4.8 cm Barbie (Z6) / Wakanda (Z4) | 456.88 | 8 |
| p09 | 26.1 | 4 | 50.9 | 25.2 | 24.8 | 31.7 / 41.7 / 27.8 (4 robots) | 3.2 cm Dora (Z5) / Wakanda (Z4) | 620.04 | 3 |
| p10 | 25.9 | 4 | 64.6 | 14.1 | 22.3 | 27.9 / 58.2 / 14.9 (4 robots) | 0.5 cm Barbie (Z6) / Dora (Z5) | 809.72 | 11 |
| p11 | 25.9 | 4 | 43.2 | 21.2 | 36.7 | 30.6 / 37.4 / 33.7 (4 robots) | 10.9 cm Mermaid (Z10) / Midnight (Z1) | 1223.16 | 2 |
| p12 | 22.6 | 4 | 37.2 | 21.8 | 42.4 | 35.5 / 36.4 / 30.5 (4 robots) | 9.7 cm Frozen (Z9) / Sunset (Z7) | 1419.88 | 1 |
| p13 | 31.0 | 4 | 22.3 | 20.4 | 58.4 | 5.2 / 40.0 / 56.1 (3 robots) | 5.9 cm Mermaid (Z10) / Midnight (Z1) | 1578.16 | 7 |
| p14 | 24.8 | 4 | 42.1 | 25.7 | 33.5 | 10.3 / 39.0 / 51.5 (3 robots) | 8.9 cm Mermaid (Z10) / Midnight (Z1) | 1760.84 | 4 |
| p15 | 36.1 | 4 | 22.3 | 25.7 | 53.0 | 7.9 / 37.4 / 56.0 (4 robots) | 7.5 cm Mermaid (Z10) / Midnight (Z1) | 1941.36 | 3 |
| **flight** | 2498.4 pair-s | | **40.7** | **25.1** | **35.2** | 23.2 / 46.8 / 31.5 (1951.2 pair-s) | | | |

## Close approaches (both robots stereo-tracked, centre separation < 20 cm)

| parabola | pair | t_ref s | min cm | dur s | tiers | e95 m | certified bound m |
|---|---|---|---|---|---|---|---|
| p00 | Barbie (Z6) / Dora (Z5) | 80.88 | 10.9 | 0.24 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p00 | Barbie (Z6) / Dora (Z5) | 82.48 | 11.8 | 0.56 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p02 | Dora (Z5) / Pembroke (Z3) | 1134.88 | 17.3 | 0.08 | stereo_mixed + stereo_polka | [0.222, 0.45] | 0.0 |
| p02 | Dora (Z5) / Pembroke (Z3) | 1135.12 | 16.1 | 0.12 | stereo_mixed + stereo_polka | [0.222, 0.45] | 0.0 |
| p02 | Pembroke (Z3) / Wakanda (Z4) | 1128.68 | 12.4 | 1.08 | stereo_mixed + stereo_mixed | [0.238, 0.238] | 0.0 |
| p02 | Pembroke (Z3) / Wakanda (Z4) | 1130.36 | 17.1 | 0.32 | stereo_polka + stereo_polka | [0.322, 0.322] | 0.049 |
| p02 | Pembroke (Z3) / Wakanda (Z4) | 1132.32 | 13.6 | 0.28 | stereo_mixed + stereo_polka | [0.248, 0.322] | 0.0 |
| p03 | Dora (Z5) / Wakanda (Z4) | 1298.84 | 5.3 | 1.04 | stereo_polka + stereo_polka | [0.358, 0.322] | 0.0 |
| p04 | Barbie (Z6) / Dora (Z5) | 1486.32 | 2.7 | 0.56 | stereo_mixed + stereo_polka | [0.222, 0.843] | 0.0 |
| p04 | Dora (Z5) / Pembroke (Z3) | 1480.92 | 16.4 | 0.28 | stereo_polka + stereo_polka | [0.322, 0.843] | 0.0 |
| p05 | Barbie (Z6) / Dora (Z5) | 1663.24 | 15.8 | 1.2 | stereo_rod + stereo_mixed | [0.068, 0.238] | 1.171 |
| p05 | Dora (Z5) / Pembroke (Z3) | 1661.96 | 15.8 | 0.12 | stereo_polka + stereo_mixed | [0.322, 0.266] | 0.0 |
| p06 | Dora (Z5) / Pembroke (Z3) | 21.04 | 18.1 | 1.36 | stereo_mixed + stereo_mixed | [0.309, 0.215] | 0.0 |
| p06 | Dora (Z5) / Pembroke (Z3) | 23.56 | 19.3 | 0.08 | stereo_mixed + stereo_mixed | [0.309, 0.215] | 0.0 |
| p06 | Dora (Z5) / Pembroke (Z3) | 25.0 | 20.0 | 0.04 | stereo_rod + stereo_mixed | [0.068, 0.215] | 0.027 |
| p06 | Dora (Z5) / Pembroke (Z3) | 41.44 | 18.5 | 0.2 | stereo_rod + stereo_mixed | [0.068, 0.215] | 0.021 |
| p07 | Dora (Z5) / Pembroke (Z3) | 261.92 | 17.5 | 0.08 | stereo_polka + stereo_rod | [0.539, 0.068] | 0.0 |
| p07 | Dora (Z5) / Wakanda (Z4) | 261.92 | 4.2 | 0.16 | stereo_polka + stereo_mixed | [0.539, 0.215] | 0.0 |
| p07 | Pembroke (Z3) / Wakanda (Z4) | 261.32 | 8.2 | 0.96 | stereo_rod + stereo_rod | [0.068, 0.068] | 0.0 |
| p07 | Pembroke (Z3) / Wakanda (Z4) | 262.56 | 3.4 | 0.44 | stereo_rod + stereo_mixed | [0.068, 0.309] | 0.358 |
| p08 | Barbie (Z6) / Wakanda (Z4) | 447.6 | 19.5 | 0.04 | stereo_mixed + stereo_mixed | [0.172, 0.172] | 0.0 |
| p08 | Barbie (Z6) / Wakanda (Z4) | 454.36 | 17.8 | 0.2 | stereo_polka + stereo_polka | [0.827, 0.651] | 1.014 |
| p08 | Barbie (Z6) / Wakanda (Z4) | 456.56 | 8.7 | 1.72 | stereo_polka + stereo_polka | [0.827, 0.651] | 0.0 |
| p08 | Barbie (Z6) / Wakanda (Z4) | 456.88 | 4.8 | 0.4 | stereo_polka + stereo_polka | [0.827, 0.651] | 0.0 |
| p08 | Dora (Z5) / Pembroke (Z3) | 441.56 | 8.8 | 0.12 | stereo_rod + stereo_mixed | [0.068, 0.215] | 0.0 |
| p08 | Dora (Z5) / Wakanda (Z4) | 442.0 | 18.3 | 0.16 | stereo_rod + stereo_mixed | [0.068, 0.24] | 0.009 |
| p08 | Dora (Z5) / Wakanda (Z4) | 442.6 | 15.7 | 0.36 | stereo_rod + stereo_polka | [0.068, 0.827] | 0.205 |
| p08 | Pembroke (Z3) / Wakanda (Z4) | 438.36 | 14.2 | 0.28 | stereo_polka + stereo_polka | [0.827, 0.827] | 0.0 |
| p09 | Barbie (Z6) / Dora (Z5) | 623.0 | 14.2 | 0.2 | stereo_polka + stereo_polka | [0.539, 0.539] | 0.0 |
| p09 | Dora (Z5) / Pembroke (Z3) | 620.8 | 17.6 | 0.24 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p09 | Dora (Z5) / Wakanda (Z4) | 620.04 | 3.2 | 0.24 | stereo_polka + stereo_mixed | [0.539, 0.45] | 1.069 |
| p10 | Barbie (Z6) / Dora (Z5) | 809.72 | 0.5 | 0.88 | stereo_rod + stereo_rod | [0.068, 0.068] | 0.0 |
| p10 | Barbie (Z6) / Dora (Z5) | 817.08 | 19.1 | 0.04 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.17 |
| p10 | Barbie (Z6) / Pembroke (Z3) | 801.6 | 4.8 | 0.96 | stereo_rod + stereo_mixed | [0.068, 0.22] | 0.41 |
| p10 | Barbie (Z6) / Wakanda (Z4) | 807.68 | 5.3 | 0.68 | stereo_mixed + stereo_mixed | [0.22, 0.22] | 0.556 |
| p10 | Dora (Z5) / Wakanda (Z4) | 801.12 | 11.5 | 0.24 | stereo_polka + stereo_rod | [0.539, 0.068] | 0.0 |
| p10 | Dora (Z5) / Wakanda (Z4) | 801.52 | 5.1 | 0.52 | stereo_rod + stereo_rod | [0.068, 0.068] | 0.0 |
| p10 | Dora (Z5) / Wakanda (Z4) | 803.84 | 0.5 | 1.68 | stereo_rod + stereo_mixed | [0.068, 0.22] | 0.569 |
| p10 | Dora (Z5) / Wakanda (Z4) | 804.52 | 4.9 | 0.4 | stereo_mixed + stereo_mixed | [0.172, 0.22] | 0.646 |
| p10 | Dora (Z5) / Wakanda (Z4) | 805.08 | 18.8 | 0.04 | stereo_rod + stereo_mixed | [0.068, 0.22] | 0.588 |
| p10 | Pembroke (Z3) / Wakanda (Z4) | 798.76 | 18.1 | 0.52 | stereo_polka + stereo_polka | [0.651, 0.539] | 0.0 |
| p10 | Pembroke (Z3) / Wakanda (Z4) | 824.6 | 16.9 | 0.12 | stereo_polka + stereo_polka | [0.539, 0.651] | 0.0 |
| p11 | Frozen (Z9) / Midnight (Z1) | 1232.92 | 15.2 | 0.04 | stereo_mixed + stereo_mixed | [0.651, 0.45] | 0.25 |
| p11 | Mermaid (Z10) / Midnight (Z1) | 1223.16 | 10.9 | 0.36 | stereo_mixed + stereo_mixed | [0.24, 0.22] | 0.193 |
| p12 | Frozen (Z9) / Sunset (Z7) | 1419.88 | 9.7 | 0.16 | stereo_polka + stereo_polka | [0.651, 0.651] | 0.0 |
| p13 | Frozen (Z9) / Mermaid (Z10) | 1586.12 | 9.8 | 0.36 | stereo_rod + stereo_mixed | [0.068, 0.45] | 0.0 |
| p13 | Frozen (Z9) / Sunset (Z7) | 1580.28 | 11.9 | 0.36 | stereo_polka + stereo_polka | [0.539, 0.539] | 0.0 |
| p13 | Frozen (Z9) / Sunset (Z7) | 1581.0 | 15.5 | 0.16 | stereo_polka + stereo_polka | [0.539, 0.539] | 0.0 |
| p13 | Mermaid (Z10) / Midnight (Z1) | 1577.0 | 20.0 | 0.04 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p13 | Mermaid (Z10) / Midnight (Z1) | 1577.36 | 17.4 | 0.08 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p13 | Mermaid (Z10) / Midnight (Z1) | 1578.16 | 5.9 | 0.28 | stereo_polka + stereo_polka | [0.539, 0.539] | 0.0 |
| p13 | Mermaid (Z10) / Midnight (Z1) | 1578.52 | 8.9 | 0.2 | stereo_polka + stereo_polka | [0.45, 0.539] | 0.0 |
| p14 | Mermaid (Z10) / Midnight (Z1) | 1758.04 | 18.1 | 0.16 | stereo_polka + stereo_mixed | [0.651, 0.215] | 0.0 |
| p14 | Mermaid (Z10) / Midnight (Z1) | 1759.48 | 13.6 | 0.56 | stereo_polka + stereo_polka | [0.45, 0.45] | 0.0 |
| p14 | Mermaid (Z10) / Midnight (Z1) | 1760.84 | 8.9 | 0.28 | stereo_mixed + stereo_mixed | [0.22, 0.215] | 0.262 |
| p14 | Midnight (Z1) / Sunset (Z7) | 1758.04 | 15.4 | 0.16 | stereo_mixed + stereo_polka | [0.215, 0.539] | 0.0 |
| p15 | Frozen (Z9) / Sunset (Z7) | 1941.76 | 19.2 | 0.04 | stereo_polka + stereo_polka | [0.539, 0.539] | 0.0 |
| p15 | Mermaid (Z10) / Midnight (Z1) | 1940.44 | 15.1 | 0.44 | stereo_polka + stereo_polka | [0.651, 0.651] | 0.0 |
| p15 | Mermaid (Z10) / Midnight (Z1) | 1941.36 | 7.5 | 0.32 | stereo_polka + stereo_polka | [0.651, 0.539] | 0.0 |

## Monocular perpendicular p95 per camera (m), measured against this product's raw rod-stereo points

Each cell: 25 Hz tracks2d tree / legacy vej02_dense tree (n in brackets; 'pooled' = half-pooled, 'legacy' = tracks/pair_error_model.json, 'fb' = 0.5 m fallback).

| parabola | blue_rod | pink_rod | blue_polka | pink_polka | black_polka | body_cam |
|---|---|---|---|---|---|---|
| p00 | 0.089 (115) / 0.139 (92) | 0.089 (115) / 0.105 (98) | 0.294 (622 pooled) / 0.394 (525 pooled) | 0.156 (98) / 0.158 (67) | 0.148 (62) / 0.169 (247 pooled) | 0.5 (0 fb) / - |
| p01 | 0.086 (203) / 0.154 (168) | 0.086 (203) / 0.107 (180) | 0.318 (159) / 0.19 (84) | 0.168 (79) / 0.183 (82) | 0.132 (89) / 0.117 (71) | 0.5 (0 fb) / - |
| p02 | 0.09 (269) / 0.119 (118) | 0.09 (269) / 0.101 (198) | 0.33 (214) / 0.407 (195) | 0.364 (121) / 0.227 (535 pooled) | 0.423 (64) / 0.169 (247 pooled) | 0.5 (0 fb) / - |
| p03 | 0.089 (188) / 0.103 (113) | 0.089 (188) / 0.102 (123) | 0.135 (76) / 0.124 (76) | 0.158 (95) / 0.142 (78) | 0.13 (53) / 0.169 (247 pooled) | 0.5 (0 fb) / - |
| p04 | 0.092 (245) / 0.11 (222) | 0.092 (245) / 0.132 (190) | 0.294 (622 pooled) / 0.394 (525 pooled) | 0.445 (90) / 0.227 (535 pooled) | 0.177 (64) / 0.169 (247 pooled) | 0.5 (0 fb) / - |
| p05 | 0.092 (533) / 0.127 (478) | 0.092 (533) / 0.129 (433) | 0.281 (134) / 0.17 (136) | 0.31 (366) / 0.253 (258) | 0.441 (287) / 0.228 (80) | 0.5 (0 fb) / - |
| p06 | 0.086 (667) / 0.107 (400) | 0.086 (667) / 0.094 (455) | 0.194 (634) / 0.197 (645) | 0.922 (288) / 0.4 (243) | 0.147 (180) / 0.151 (180) | 0.262 (117 pooled) / - |
| p07 | 0.088 (613) / 0.145 (579) | 0.088 (613) / 0.106 (563) | 0.286 (575) / 0.242 (534) | 0.356 (609) / 0.369 (592) | 1.013 (104) / 0.253 (78) | 0.262 (117 pooled) / - |
| p08 | 0.089 (525) / 0.104 (465) | 0.089 (525) / 0.101 (366) | 0.27 (330) / 0.274 (316) | 0.273 (454) / 0.277 (426) | 0.248 (261) / 0.157 (207) | 0.262 (117 pooled) / - |
| p09 | 0.092 (303) / 0.108 (224) | 0.092 (303) / 0.097 (227) | 0.528 (177) / 0.185 (162) | 0.303 (265) / 0.192 (155) | 0.327 (164) / 0.262 (130) | 0.263 (61) / - |
| p10 | 0.089 (483) / 0.118 (405) | 0.089 (483) / 0.495 (316) | 0.495 (258) / 0.32 (144) | 0.273 (367) / 0.302 (318) | 0.286 (288) / 0.3 (240) | 0.262 (117 pooled) / - |
| p11 | 0.091 (387) / 0.119 (309) | 0.091 (387) / 0.117 (251) | 0.46 (93) / 0.264 (77) | 0.411 (154) / 0.266 (107) | 0.53 (56) / 0.248 (997 pooled) | 0.262 (117 pooled) / - |
| p12 | 0.092 (158) / 0.521 (156) | 0.092 (158) / 0.134 (128) | 0.816 (62) / 0.252 (1949 pooled) | 0.423 (62) / 0.183 (62) | 0.245 (62) / 0.186 (63) | 0.262 (117 pooled) / - |
| p13 | 0.092 (113) / 0.105 (107) | 0.092 (113) / 0.128 (107) | 0.333 (2206 pooled) / 0.252 (1949 pooled) | 0.399 (2355 pooled) / 0.346 (2001 pooled) | 0.288 (1237 pooled) / 0.248 (997 pooled) | 0.262 (117 pooled) / - |
| p14 | 0.088 (151) / 0.109 (144) | 0.088 (151) / 0.1 (132) | 0.333 (2206 pooled) / 0.252 (1949 pooled) | 0.399 (2355 pooled) / 0.346 (2001 pooled) | 0.197 (71) / 0.248 (997 pooled) | 0.262 (117 pooled) / - |
| p15 | 0.089 (241) / 0.118 (149) | 0.089 (241) / 0.094 (197) | 0.188 (69) / 0.252 (1949 pooled) | 0.904 (77) / 0.346 (2001 pooled) | 0.191 (51) / 0.248 (997 pooled) | 0.262 (117 pooled) / - |
