# Experimental Results Summary Report

## 1. Curated Benchmark Dataset
| Split | Cases | ATT&CK Tags | Unique Techniques | Mean Tokens | Median Tokens |
|---|---:|---:|---:|---:|---:|
| TRAM2 (conjunto cerrado) | 60 | 99 | 50 | 58.4 | 43.5 |
| AnnoCTR (conjunto abierto) | 40 | 90 | 79 | 94.9 | 88.0 |
| Total del benchmark | 100 | 189 | 114 | 73.0 | 65.0 |

## 2. Syntactic and Compilation Cascade (Block 1)
| Configuration | N | CR (%) | PyYAML (%) | Schema (%) | pySigma (%) | Schema Acc. (%) | Markdown Fence Fail (%) | YAML Fail Without Fences (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3B Libre | 100 | 0.0 | 98.0 | 0.0 | 0.0 | 72.9 | 0.0 | 2.0 |
| 3B GBNF | 100 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 |
| 7B Libre | 100 | 88.0 | 89.0 | 89.0 | 88.0 | 89.0 | 0.0 | 11.0 |
| 7B GBNF | 100 | 99.0 | 100.0 | 100.0 | 99.0 | 100.0 | 0.0 | 0.0 |

## 3. Semantic MITRE ATT&CK Performance
| Corpus | Configuration | Exact P (%) | Exact R (%) | Exact Micro-F1 (%) | Exact Macro-F1 (%) | Parent Micro-F1 (%) | Parent Macro-F1 (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| TRAM2 | 3B Libre | 3.1 | 3.0 | 3.1 | 2.8 | 9.4 | 8.6 |
| TRAM2 | 3B GBNF | 2.8 | 5.1 | 3.6 | 3.7 | 10.8 | 9.4 |
| TRAM2 | 7B Libre | 7.0 | 4.0 | 5.1 | 5.1 | 12.9 | 13.3 |
| TRAM2 | 7B GBNF | 6.6 | 10.1 | 8.0 | 8.7 | 17.2 | 18.1 |
| AnnoCTR | 3B Libre | 0.0 | 0.0 | 0.0 | 0.0 | 5.7 | 4.3 |
| AnnoCTR | 3B GBNF | 0.0 | 0.0 | 0.0 | 0.0 | 8.1 | 5.0 |
| AnnoCTR | 7B Libre | 2.4 | 1.1 | 1.5 | 0.4 | 9.1 | 6.2 |
| AnnoCTR | 7B GBNF | 2.9 | 3.3 | 3.1 | 1.2 | 12.9 | 8.7 |
| Global | 3B Libre | 1.9 | 1.6 | 1.7 | 1.7 | 7.7 | 6.9 |
| Global | 3B GBNF | 1.7 | 2.6 | 2.0 | 2.2 | 9.6 | 7.6 |
| Global | 7B Libre | 5.1 | 2.6 | 3.5 | 3.2 | 11.1 | 10.5 |
| Global | 7B GBNF | 5.1 | 6.9 | 5.9 | 5.7 | 15.3 | 14.3 |

## 4. Operational Telemetry (Median and IQR)
| Configuration | TTFT ms (IQR) | TPOT ms/tok (IQR) | Throughput t/s (IQR) | Latency s (IQR) | GBNF Overhead (%) |
|---|---:|---:|---:|---:|---:|
| 3B Libre | 400.6 (27.5) | 16.3 (0.1) | 54.5 (1.1) | 3.47 (0.29) | -- |
| 3B GBNF | 435.6 (70.6) | 38.6 (1.4) | 24.4 (0.6) | 7.13 (1.03) | +105.4% |
| 7B Libre | 828.2 (57.5) | 39.5 (0.1) | 22.2 (0.4) | 6.59 (0.70) | -- |
| 7B GBNF | 844.7 (59.6) | 63.1 (0.7) | 14.7 (0.3) | 11.29 (1.95) | +71.4% |

## 5. Non-Parametric Statistical Tests (Free vs. GBNF)
### Qwen2.5-3B-Instruct
- **McNemar exact test (Compilability):** free=0/gbnf=1: 100, free=1/gbnf=0: 0, two-sided p = 1.57772e-30
- **Wilcoxon signed-rank test (Case-level Exact F1):** W = 8.50, p = 0.67329
- **Wilcoxon signed-rank test (Stability Latency, n=60):** W = 0.00, p = 1.62956e-11
### Qwen2.5-7B-Instruct
- **McNemar exact test (Compilability):** free=0/gbnf=1: 12, free=1/gbnf=0: 1, two-sided p = 0.00341797
- **Wilcoxon signed-rank test (Case-level Exact F1):** W = 18.00, p = 0.177749
- **Wilcoxon signed-rank test (Stability Latency, n=60):** W = 6.00, p = 2.20597e-11

## 6. Retry Ablation Summary (Qwen2.5-7B-Instruct)
- Initial failed cases (K=0): 12 / 100
- Recovered at K=1: 2
- Recovered at K=2: 0
- Persistent failures after K=2: 10
- Extra retry tokens consumed: 34,190
- Mean cumulative latency: K=0 5.79s, K=1 6.78s, K=2 7.66s vs. Single-pass GBNF 10.40s (CR=99.0%)

## 7. Qualitative Case Studies (3 Distinct Cases Extracted from SQLite)
### Case 1: Complete Compilation and ATT&CK Match (GBNF)
- **Case ID:** `tram2_048` (Source: `tram2`, Model: `Qwen2.5-7B-Instruct`, Mode: `gbnf`)
- **Ground Truth Tags:** `["attack.t1562.001"]`
- **Predicted Tags:** `["attack.t1562.001"]` (Exact F1 = 1.00)
- **Generated Sigma Rule:**
```yaml
title: 'Driver patches Microsoft Defender to reduce integrity level'
id: 5f4dcc3b-5aa7-4b7b-8c8f-3d849b291a82
status: experimental
description: 'The driver patches the Microsoft Defender (MsMpEng.exe) to reduce its integrity level from system to untrusted.'
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    Image|endswith: '\msmpeng.exe'
    CommandLine|contains: 'patch integrity level'
  condition: selection
level: high
tags:
  - attack.t1562.001
```
- **Transpiled Lucene Query:**
```text
Image:*\\msmpeng.exe AND CommandLine:*patch\ integrity\ level*
```

### Case 2: Free-Mode Failure Resolved by GBNF
- **Case ID:** `tram2_009` (Source: `tram2`, Model: `Qwen2.5-7B-Instruct`)
- **Free-Mode Failure Stage:** `yaml` (had_markdown_fences=False)
- **Free-Mode Error:** `PyYAML parse error: while scanning a block scalar
  in "<unicode string>", line 10, column 42:
     ... ndLine|contains: 'ComputerName' |or| CommandLine|contains: 'Oper ... 
                                         ^
expected chomping or indentation indicators, but found 'o'
  in "<unicode string>", line 10, column 43:
     ... dLine|contains: 'ComputerName' |or| CommandLine|contains: 'Opera ... 
                                         ^`
- **Free-Mode Raw Output (truncated to 600 chars):**
```text
title: Detect RATs gathering system and network information
id: 5f4dcc3b-5aa7-4b7b-8c8f-3d849b291a82
status: experimental
description: Detects the use of Remote Access Tools (RATs) that gather system information such as computer name and operating system, and IP address of the victim machine.
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    CommandLine|contains: 'ComputerName' |or| CommandLine|contains: 'OperatingSystem' |or| CommandLine|contains: 'IP address'
  condition: selection
level: high
tags:
  - attack.t1016
```
- **GBNF Compilable Output:**
```yaml
title: 'RAT gathering system and network information'
id: 5f4dcc3b-5aa7-4b7b-8c8f-3d849b291a82
status: experimental
description: 'RATs collecting system information such as computer name and operating system, and IP address of the victim machine.'
logsource:
  category: process_creation
  product: windows
detection:
  selection:
    CommandLine|contains: 'ComputerName'
    CommandLine|contains: 'OperatingSystem'
    CommandLine|contains: 'IP address'
  condition: selection
level: high
tags:
  - attack.t1016
  - attack.t1059.001
```
- **GBNF Compiled Lucene Query:**
```text
CommandLine:*IP\ address*
```

### Case 3: Technique vs. Sub-Technique Granularity Confusion
- **Case ID:** `tram2_021` (Source: `tram2`, Model: `Qwen2.5-7B-Instruct`, Mode: `free`)
- **Ground Truth Tags:** `["attack.t1053.005"]`
- **Predicted Tags:** `["attack.t1053.003"]`
- **Scores:** Exact F1 = 0.00 vs. Parent F1 = 1.00
- **CTI Excerpt:**
```text
-O ""https://qwavemediaservice[.]net/hkcu/qt.php/?dt=%computername%-QT-2&ct=QT""" /f Figure 4: Scheduled task The second scheduled task created attempts to execute the payload downloaded by the other task: "C:\Windows\System32\schtasks.exe" /create /sc MINUTE /mo 20 /TN \Windows\DWM\DWMCORELIB /TR
```
